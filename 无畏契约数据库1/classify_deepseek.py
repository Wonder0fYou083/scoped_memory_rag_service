# -*- coding: utf-8 -*-
"""
无畏契约语料 DeepSeek 分类器 + 单文件 JSON 数据库生成
=====================================================
- 读取 raw_entries.json（爬虫产物）
- 调用 DeepSeek (deepseek-chat, api.deepseek.com) 对每条语料分类
- API key 从环境变量 ANTHROPIC_AUTH_TOKEN 读取（不写入任何文件、不打印）
- 输出单文件 JSON 数据库，内含分类嵌套结构（主类 → 子类 → 条目）
"""

import json
import os
import re
import sys
import time
from collections import defaultdict
from datetime import datetime

import requests

API_URL = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-chat"
BATCH = 12  # 每批分类条数
MAX_CONTENT = 260  # 每条语料喂给模型的字符上限

CATEGORIES = ["游戏术语与黑话", "赛事热点", "经典信息与背景", "其他"]

SYSTEM_PROMPT = (
    "你是《无畏契约》(VALORANT) 游戏内容分类专家。"
    "对给定的每条语料，必须归类到以下主类之一：\n"
    "- 游戏术语与黑话：玩家黑话、术语解释、对局/枪械/角色技巧、教学、机制讲解\n"
    "- 赛事热点：职业比赛、战队、选手、冠军赛/VCT/大师赛、赛程赛果、赛事报道\n"
    "- 经典信息与背景：世界观、背景故事、角色设定、地图设定、版本更新、经典科普\n"
    "- 其他：无法明确归入上述三类的\n"
    "每条还需给出：subcategory（细分主题，如：枪械术语/对局黑话/英雄称呼/赛事战报/版本更新/世界观等）、"
    "confidence（0到1的浮点数）、tags（2到5个关键词）、reason（一句话理由）。\n"
    "只输出一个 JSON 数组，不要输出任何其他文字或代码块标记。"
)

USER_TEMPLATE = (
    "以下是要分类的语料列表（每条含 id、title、content、source）：\n"
    "{items}\n"
    "请输出 JSON 数组，元素顺序与列表一致，格式为：\n"
    '[{{"id":"<id>","category":"<主类>","subcategory":"<子类>","confidence":0.9,"tags":["tag1","tag2"],"reason":"<一句话>"}}]'
)


def get_api_key():
    """从环境变量读取 DeepSeek key，绝不打印"""
    key = os.environ.get("ANTHROPIC_AUTH_TOKEN", "")
    if not key:
        sys.exit("[FATAL] 环境变量 ANTHROPIC_AUTH_TOKEN 为空，无法调用 DeepSeek")
    return key


def chunk(items, n):
    for i in range(0, len(items), n):
        yield items[i:i + n]


def call_deepseek(key, user_content):
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        "temperature": 0,
        "max_tokens": 4096,
    }
    r = requests.post(
        API_URL,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json=payload, timeout=120,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def parse_response(text):
    """从模型输出中提取 JSON 数组（容忍 ```json 包裹）"""
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if m:
        text = m.group(1).strip()
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end == -1:
        raise ValueError("未找到 JSON 数组")
    return json.loads(text[start:end + 1])


def classify_batch(key, batch):
    """对一批条目调用 DeepSeek 分类，返回 {id: {分类结果}}"""
    items = []
    for e in batch:
        content = e["content"][:MAX_CONTENT]
        items.append({"id": e["id"], "title": e["title"][:120], "content": content, "source": e["source"]})
    user = USER_TEMPLATE.format(items=json.dumps(items, ensure_ascii=False))
    text = call_deepseek(key, user)
    parsed = parse_response(text)
    if len(parsed) != len(batch):
        raise ValueError(f"返回条数 {len(parsed)} != 输入 {len(batch)}")
    return {p["id"]: p for p in parsed}


def classify_all(raw_entries):
    key = get_api_key()
    results = {}
    total = len(raw_entries)
    for i, batch in enumerate(chunk(raw_entries, BATCH), 1):
        for attempt in range(2):
            try:
                res = classify_batch(key, batch)
                results.update(res)
                ok = len(results)
                print(f"  [batch {i}/{(total + BATCH - 1) // BATCH}] 完成 {ok}/{total}")
                break
            except Exception as e:
                if attempt == 0:
                    print(f"  [retry] batch {i}: {str(e)[:80]}")
                    time.sleep(2)
                else:
                    print(f"  [fail] batch {i}: {str(e)[:120]}")
                    # 兜底：整批按 genre_hint 归类，不中断
                    for e in batch:
                        results[e["id"]] = {
                            "id": e["id"],
                            "category": e.get("genre_hint") or "其他",
                            "subcategory": "（模型分类失败，采用来源初判）",
                            "confidence": 0.0,
                            "tags": [e.get("genre_hint") or "未分类"],
                            "reason": "DeepSeek 批量分类失败，回退到来源侧初判",
                        }
        time.sleep(0.4)
    return results


def build_database(raw_entries, classifications):
    """构建单文件 JSON 数据库（主类 → 子类 → 条目）"""
    by_cat = defaultdict(lambda: defaultdict(list))
    cat_count = defaultdict(int)
    for e in raw_entries:
        c = classifications.get(e["id"], {})
        cat = c.get("category", "其他")
        if cat not in CATEGORIES:
            cat = "其他"
        sub = c.get("subcategory", "未分组") or "未分组"
        cat_count[cat] += 1
        entry = dict(e)
        entry["classification"] = c
        by_cat[cat][sub].append(entry)

    # 子类内按发布时间/播放量降序粗排
    for cat in by_cat:
        for sub in by_cat[cat]:
            by_cat[cat][sub].sort(key=lambda x: (x.get("publish_date") or "", -(x.get("stats") or {}).get("play", 0)))

    categories = {}
    for cat in CATEGORIES:
        if cat not in by_cat:
            continue
        subs = by_cat[cat]
        sub_out = {}
        for sub in sorted(subs, key=lambda s: -len(subs[s])):
            sub_out[sub] = {"count": len(subs[sub]), "entries": subs[sub]}
        categories[cat] = {"count": cat_count[cat], "subcategories": sub_out}

    db = {
        "meta": {
            "database": "无畏契约语料数据库",
            "game": "无畏契约 VALORANT",
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "total_entries": len(raw_entries),
            "classification_engine": f"{MODEL} @ api.deepseek.com",
            "data_sources": ["bilibili(搜索API)", "gamersky(专题页)"],
            "excluded_sources": ["贴吧", "百度百科"],
            "note": "单文件 JSON，内含 主类→子类→条目 三级分类结构",
        },
        "classification_system": {
            "游戏术语与黑话": "玩家黑话、术语、对局/枪械/角色技巧、教学、机制",
            "赛事热点": "职业比赛、战队、选手、VCT/大师赛/冠军赛、赛事报道",
            "经典信息与背景": "世界观、背景故事、角色设定、地图设定、版本更新、经典科普",
            "其他": "未能明确归类的条目",
        },
        "category_stats": dict(cat_count),
        "categories": categories,
    }
    return db


def main():
    base = os.path.dirname(os.path.abspath(__file__))
    raw_path = os.path.join(base, "raw_entries.json")
    out_path = os.path.join(base, "无畏契约数据库.json")

    with open(raw_path, "r", encoding="utf-8") as f:
        raw_entries = json.load(f)
    print(f"== 读取 {len(raw_entries)} 条原始语料")

    print("== DeepSeek 分类中（每批 %d 条）==" % BATCH)
    classifications = classify_all(raw_entries)
    print(f"== 分类完成：{len(classifications)} 条")

    db = build_database(raw_entries, classifications)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(db, f, ensure_ascii=False, indent=2)
    print(f"== 数据库已生成 -> {out_path}")
    print("== 分类统计：")
    for cat, n in db["category_stats"].items():
        print(f"     {cat}: {n}")


if __name__ == "__main__":
    main()
