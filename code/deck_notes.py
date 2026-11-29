"""Collect the speaker notes (<aside>) of a Slides deck folder into one Markdown pitch script.

Usage: python deck_notes.py <deck_dir> <out.md> "<heading>"
"""
import html
import json
import re
import sys


def main():
    deck_dir, out, heading = sys.argv[1:4]
    deck = json.load(open(f"{deck_dir}/project/deck.json", encoding="utf-8"))
    lines, words = [f"# {heading}", ""], 0
    for i, sid in enumerate(deck["order"], 1):
        s = open(f"{deck_dir}/project/slides/{sid}.html", encoding="utf-8").read()
        m = re.search(r'<(h1|h2|p) class="(t|t c|big|big w)"[^>]*>(.*?)</\1>', s, re.S)
        title = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", m.group(3))).split()) if m else sid
        note = re.search(r"<aside>(.*?)</aside>", s, re.S)
        note = html.unescape(note.group(1)).strip() if note else ""
        words += len(note.split())
        lines += [f"### {i}. {title}", "", note, ""]
    lines.insert(2, f"About {words} words in total, roughly {words / 130:.1f} minutes at 130 words per minute.")
    lines.insert(3, "")
    open(out, "w", encoding="utf-8").write("\n".join(lines))
    print(out, words, "words")


if __name__ == "__main__":
    main()
