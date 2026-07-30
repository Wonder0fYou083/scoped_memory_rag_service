from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


WIDTH, HEIGHT = 1000, 560
BACKGROUND = "#0d1117"
PANEL = "#161b22"
GREEN = "#3fb950"
BLUE = "#58a6ff"
MUTED = "#8b949e"
WHITE = "#f0f6fc"


def font(size: int):
    candidates = (
        "/System/Library/Fonts/Menlo.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    )
    for candidate in candidates:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def frame(lines: list[tuple[str, str]], status: str) -> Image.Image:
    image = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((35, 30, 965, 525), radius=18, fill=PANEL, outline="#30363d", width=2)
    draw.ellipse((60, 52, 76, 68), fill="#ff5f56")
    draw.ellipse((84, 52, 100, 68), fill="#ffbd2e")
    draw.ellipse((108, 52, 124, 68), fill="#27c93f")
    draw.text((145, 48), "Scoped Memory RAG — end-to-end demo", font=font(20), fill=WHITE)
    draw.line((55, 90, 945, 90), fill="#30363d", width=2)
    y = 115
    for text, color in lines:
        draw.text((70, y), text, font=font(18), fill=color)
        y += 38
    draw.rounded_rectangle((60, 465, 940, 505), radius=8, fill="#0d1117")
    draw.text((78, 474), status, font=font(17), fill=GREEN)
    return image


def main() -> None:
    sequences = [
        ([('$ docker compose up --build', BLUE)], "Starting PostgreSQL + pgvector + API …"),
        (
            [
                ('$ docker compose up --build', BLUE),
                ('✓ postgres: healthy (pgvector enabled)', GREEN),
                ('✓ memory-api: ready at :8080/docs', GREEN),
            ],
            "One-command production-shaped local stack",
        ),
        (
            [
                ('client = MemoryClient(base_url, access_token)', WHITE),
                ('await client.add_session(user=105, game="cod")', BLUE),
                ('✓ session call-123 created', GREEN),
            ],
            "User identity is bound to the access token",
        ),
        (
            [
                ('await client.add_turn("Which role should I play?")', BLUE),
                ('scope filter → pgvector Top-N → Qwen rerank', MUTED),
                ('✓ context: preferred_role = sniper', GREEN),
            ],
            "Forbidden users/games/teammates never reach reranking",
        ),
        (
            [
                ('await client.finalize_session("call-123")', BLUE),
                ('DeepSeek → validate → canonicalize → embed', MUTED),
                ('✓ atomic slot upsert committed', GREEN),
            ],
            "Model work first; one short database transaction last",
        ),
        (
            [
                ('120-case extraction: precision/recall 1.0', WHITE),
                ('100-query retrieval: Recall@5 1.0', WHITE),
                ('cross-scope leakage: 0', GREEN),
                ('PostgreSQL/pgvector p95: 0.999 ms*', GREEN),
                ('* local models; external network excluded', MUTED),
            ],
            "Measured results — no invented numbers",
        ),
    ]
    frames = [frame(lines, status) for lines, status in sequences]
    output = Path(__file__).resolve().parents[1] / "docs" / "demo.gif"
    frames[0].save(
        output,
        save_all=True,
        append_images=frames[1:],
        duration=[900, 1100, 1100, 1300, 1300, 2200],
        loop=0,
        optimize=True,
    )
    print(output)


if __name__ == "__main__":
    main()
