# -*- coding: utf-8 -*-
"""
无畏契约（VALORANT）语料爬虫
================================
参考 crawl4ai 的异步爬取 + 结构化提取设计思路：
  · 任务式抓取（按数据源分组，限速串行，可恢复）
  · 结构化提取（B站公开 JSON API / 游民星空 HTML 解析）
  · 统一干净的条目对象 CrawledEntry

数据源：
  1) Bilibili   —— 搜索公开 API，视频标题/描述/UP主/播放量 等语料（主源）
  2) Gamersky   —— 无畏契约专题页文章，新闻/攻略/赛事/版本 语料（辅源）

禁用数据源：贴吧、百度百科。
"""

import json
import os
import re
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime

import requests

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
HDRS = {"User-Agent": UA, "Accept": "application/json, text/plain, */*", "Referer": "https://www.bilibili.com/"}

# B站搜索关键词分组（按目标内容主题组织）
BILI_KEYWORDS = {
    "游戏术语与黑话": [
        "无畏契约 术语", "无畏契约 黑话", "无畏契约 专业术语",
        "无畏契约 新手教学", "无畏契约 游戏机制", "无畏契约 枪械教学",
        "无畏契约 角色教学", "无畏契约 意识教学",
    ],
    "赛事热点": [
        "无畏契约 全球冠军赛", "无畏契约 大师赛", "无畏契约 联赛",
        "无畏契约 EDG", "无畏契约 赛事", "无畏契约 战队",
    ],
    "经典信息与背景": [
        "无畏契约 世界观", "无畏契约 背景故事", "无畏契约 角色背景",
        "无畏契约 版本更新", "无畏契约 地图", "无畏契约 历史",
    ],
}

# 游民星空专题页
GAMERSKY_INDEX = "https://www.gamersky.com/z/valorant/"
# 标题命中以下关键词才爬正文（控制请求量）
GAMERSKY_DEEP_HITS = ["术语", "设置", "上分", "教学", "详解", "机制", "攻略",
                      "战报", "冠军", "VCT", "赛事", "版本更新", "背景", "故事",
                      "地图", "CG", "更新公告", "皮肤", "评测"]

GAMERSKY_GENRE_HINT = {
    "术语": "游戏术语与黑话", "设置": "游戏术语与黑话", "上分": "游戏术语与黑话",
    "教学": "游戏术语与黑话", "详解": "游戏术语与黑话", "机制": "游戏术语与黑话",
    "攻略": "游戏术语与黑话", "皮肤": "游戏术语与黑话", "评测": "游戏术语与黑话",
    "战报": "赛事热点", "冠军": "赛事热点", "VCT": "赛事热点", "赛事": "赛事热点",
    "版本更新": "经典信息与背景", "背景": "经典信息与背景", "故事": "经典信息与背景",
    "地图": "经典信息与背景", "CG": "经典信息与背景", "更新公告": "经典信息与背景",
}


@dataclass
class CrawledEntry:
    """统一条目结构（参考 crawl4ai 的 CrawlResult 思路）"""
    id: str
    title: str
    content: str
    source: str                 # bilibili | gamersky
    source_url: str
    author: str = ""
    publish_date: str = ""
    stats: dict = field(default_factory=dict)
    seed_keyword: str = ""
    genre_hint: str = ""        # 来源侧初判主题（供 DeepSeek 复核）
    classification: dict = field(default_factory=dict)


def clean_html(text):
    """清理 HTML 标签与 B站高亮标签"""
    if not text:
        return ""
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


class BiliCrawler:
    """B站搜索语料爬虫（公开 JSON API）"""

    def __init__(self):
        self.session = self._new_session()
        self._seq = 0

    def _new_session(self):
        s = requests.Session()
        s.headers.update(HDRS)
        try:
            s.get("https://www.bilibili.com", timeout=20)  # 先取 buvid cookie
        except Exception:
            pass
        return s

    def _bvid(self):
        self._seq += 1
        return f"BILI-{self._seq:04d}"

    def search_one(self, keyword):
        """搜索单个关键词第 1 页，返回条目列表。失败返回 []"""
        try:
            r = self.session.get(
                "https://api.bilibili.com/x/web-interface/search/type",
                params={"search_type": "video", "keyword": keyword, "page": 1},
                timeout=20,
            )
            j = r.json()
            if j.get("code") != 0:
                return [], j.get("code")
            results = j["data"].get("result") or []
            entries = []
            for v in results:
                if not v.get("bvid"):
                    continue
                title = clean_html(v.get("title", ""))
                desc = clean_html(v.get("description", ""))
                content = title + ("｜" + desc if desc else "")
                pub = datetime.fromtimestamp(v.get("pubdate", 0)).strftime("%Y-%m-%d") if v.get("pubdate") else ""
                entries.append(CrawledEntry(
                    id=self._bvid(),
                    title=title,
                    content=content,
                    source="bilibili",
                    source_url=f"https://www.bilibili.com/video/{v['bvid']}",
                    author=v.get("author", ""),
                    publish_date=pub,
                    stats={"play": v.get("play", 0), "danmaku": v.get("video_review", 0)},
                    seed_keyword=keyword,
                ))
            return entries, 0
        except Exception as e:
            return [], f"EXC:{e}"

    def run(self):
        """按关键词组抓取，限速防风控"""
        all_entries = []
        seen = set()
        for genre, keywords in BILI_KEYWORDS.items():
            for kw in keywords:
                entries, code = self.search_one(kw)
                if not entries:
                    # 风控/失败 → 重建 session 重试一次
                    time.sleep(3)
                    self.session = self._new_session()
                    entries, code2 = self.search_one(kw)
                    if not entries:
                        print(f"  [skip] bilibili kw={kw} code={code or code2}")
                        time.sleep(2)
                        continue
                fresh = [e for e in entries if e.source_url not in seen]
                for e in fresh:
                    e.genre_hint = genre
                    seen.add(e.source_url)
                all_entries.extend(fresh)
                print(f"  [ok] bilibili kw={kw} +{len(fresh)} (累计 {len(all_entries)})")
                time.sleep(2.2)  # 限速，避免 412
        return all_entries


class GamerskyCrawler:
    """游民星空无畏契约专题页爬虫"""

    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update(HDRS)
        self._seq = 0

    def _gid(self):
        self._seq += 1
        return f"GSKY-{self._seq:04d}"

    def list_articles(self):
        """解析专题页，返回 [(url, title)]"""
        r = self.session.get(GAMERSKY_INDEX, timeout=25)
        r.encoding = "utf-8"
        pairs = re.findall(r'<a[^>]+href="(https://www\.gamersky\.com/[^"]+\.shtml)"[^>]*title="([^"]{6,100})"', r.text)
        seen, out = set(), []
        for url, title in pairs:
            if url in seen:
                continue
            seen.add(url)
            out.append((url, clean_html(title)))
        return out

    def fetch_article(self, url):
        """抓取文章正文，返回 (title, date, text, author)"""
        try:
            r = self.session.get(url, headers={"User-Agent": UA}, timeout=25)
            r.encoding = "utf-8"
            t = r.text
            h1 = re.findall(r"<h1[^>]*>([^<]+)</h1>", t)
            title = clean_html(h1[0]) if h1 else ""
            tm = re.findall(r"(20\d\d-\d\d-\d\d \d\d:\d\d)", t)
            date = tm[0] if tm else ""
            ps = re.findall(r"<p[^>]*>(.*?)</p>", t, re.S)
            paras = []
            for p in ps:
                c = re.sub(r"<[^>]+>", "", p).strip()
                if len(c) > 15 and "游民星空" not in c and not c.startswith("gsVideo"):
                    paras.append(c)
            body = "\n".join(paras[:14])  # 摘要，避免过长
            return title, date, body, ""
        except Exception as e:
            return "", "", "", f"EXC:{e}"

    def run(self):
        articles = self.list_articles()
        print(f"  [info] gamersky 专题页发现 {len(articles)} 篇文章")
        entries = []
        seen = set()
        for url, title in articles:
            if url in seen:
                continue
            seen.add(url)
            hint = ""
            for kw, genre in GAMERSKY_GENRE_HINT.items():
                if kw in title:
                    hint = genre
                    break
            if hint and "皮肤" not in title:  # 皮肤评测与术语弱相关，跳过正文爬取
                t2, date, body, err = self.fetch_article(url)
                if err:
                    print(f"  [skip] gamersky {url[:60]} {err}")
                else:
                    content = body or t2
                    entries.append(CrawledEntry(
                        id=self._gid(), title=t2 or title, content=content,
                        source="gamersky", source_url=url, publish_date=date,
                        seed_keyword="gamersky:" + title[:20], genre_hint=hint,
                    ))
                    print(f"  [ok] gamersky 正文: {t2[:40]}...")
                time.sleep(1.6)
            else:
                # 只保留标题条目
                entries.append(CrawledEntry(
                    id=self._gid(), title=title, content=title,
                    source="gamersky", source_url=url,
                    seed_keyword="gamersky-index", genre_hint=hint,
                ))
        return entries


def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))
    raw_path = os.path.join(out_dir, "raw_entries.json")

    print("== [1/2] 爬取 Bilibili ==")
    bili = BiliCrawler()
    bili_entries = bili.run()
    print(f"  Bilibili 合计 {len(bili_entries)} 条")

    print("== [1/2] 爬取 Gamersky ==")
    gsky = GamerskyCrawler()
    gsky_entries = gsky.run()
    print(f"  Gamersky 合计 {len(gsky_entries)} 条")

    all_entries = bili_entries + gsky_entries
    payload = [asdict(e) for e in all_entries]
    with open(raw_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    print(f"== 完成：共 {len(payload)} 条原始条目 -> {raw_path}")


if __name__ == "__main__":
    main()
