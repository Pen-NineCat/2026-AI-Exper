#!/usr/bin/env python3
"""下载第一试卷网的高中英语资源，并整理成四类题型的 JSON。"""
import argparse
import hashlib
import json
import re
import subprocess
import time
import uuid
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

OPTION_RE = re.compile(
    r"A\s*[.．、]\s*(.*?)\s*B\s*[.．、]\s*(.*?)\s*C\s*[.．、]\s*(.*?)\s*D\s*[.．、]\s*(.*)",
    re.S,
)
OUTPUT_NAMES = {
    "reading": "reading.json",
    "seven choose five": "seven_choose_five.json",
    "cloze": "cloze.json",
    "grammar_fill": "grammar_fill.json",
}


def inline(value):
    return re.sub(r"\s+", " ", value.replace("[pic]", "")).strip()


def base_record(kind, title):
    return {
        "id": str(uuid.uuid1()),
        "type": kind,
        "source_site": "shijuan1",
        "source": title,
    }


def parse_options(block):
    match = OPTION_RE.search(block)
    if not match:
        return None
    stem = inline(block[:match.start()])
    options = {f"option_{letter}": inline(value) for letter, value in zip("abcd", match.groups())}
    return stem, options


def answer_map(text):
    """从试卷后半部分读取选择答案，避开听力正文中的数字。"""
    tail = text[int(len(text) * 0.55):]
    answers = {}
    pattern = r"(?<!\d)(\d{1,2})\s*[-—–~]\s*(\d{1,2})\s*[:：]?\s*([A-G](?:\s*[A-G])*)"
    for match in re.finditer(pattern, tail):
        start, end = int(match[1]), int(match[2])
        letters = re.sub(r"\s", "", match[3])
        count = end - start + 1
        if 0 < count <= 20 and len(letters) >= count:
            answers.update(zip(range(start, end + 1), letters[:count]))
        elif 1 < count <= 20 and len(letters) == count - 1:
            # 个别原卷的区间首题号有排印错误。
            answers.update(zip(range(start + 1, end + 1), letters))
    for match in re.finditer(r"(?m)^\s*(\d{1,2})\s*[.．、]\s*([A-G])(?=\s|$)", tail):
        answers[int(match[1])] = match[2]
    return answers


def renumber(value):
    value = re.sub(r"_{2,}\s*(\d{1,2})\s*_{2,}", r"__\1__", value)
    return inline(value)


def parse_doc(text, title):
    """解析一份 Antiword 文本；版式不符合规则时跳过该题型。"""
    text = text.replace("\r", "")
    answers = answer_map(text)
    records = []

    # 阅读理解通常按 A—D 分篇，题号为 21—35。
    parts = re.split(r"(?m)^\s*([ABCD])\s*$", text)
    for i in range(1, len(parts), 2):
        chunk = parts[i + 1]
        qms = list(re.finditer(r"(?<!\d)(2[1-9]|3[0-5])\s*[.．、]", chunk))
        if not qms:
            continue
        passage = inline(chunk[:qms[0].start()])
        questions = []
        for j, match in enumerate(qms):
            number = int(match[1])
            end = qms[j + 1].start() if j + 1 < len(qms) else len(chunk)
            parsed = parse_options(chunk[match.end():end])
            if parsed and number in answers:
                content, options = parsed
                if content and all(options.values()):
                    questions.append({"question_content": content, **options, "answer": answers[number]})
        if len(passage) > 100 and len(questions) >= 3:
            records.append({**base_record("reading", title), "text": passage, "question": questions, "qa_confidence": "High"})

    # 七选五有 36—40 和 16—20 两种常见编号。
    for start_number in (36, 16):
        match = re.search(rf"_+\s*{start_number}\s*_+|(?<!\d){start_number}\s*[.．、]", text)
        if not match:
            continue
        end = text.find("A.", match.start())
        if end < 0:
            continue
        before = text[max(0, match.start() - 6000):match.start()]
        chunk = text[match.start():end + 7000]
        options = {}
        for letter, value in re.findall(r"(?m)^\s*([A-G])\s*[.．、]\s*(.+)$", chunk):
            options[f"option_{letter.lower()}"] = inline(value)
        answer = [answers[n] for n in range(start_number, start_number + 5) if n in answers]
        previous = list(re.finditer(r"(?m)^\s*D\s*[.．、].*$", before))
        body = before[previous[-1].end():] if previous else before
        body = renumber(body)
        if len(options) == 7 and len(answer) == 5 and len(body) > 100:
            records.append({**base_record("seven choose five", title), "text": body, **options, "answer": answer, "qa_confidence": "Medium"})
            break

    # 完形填空包括旧卷 20 题和新高考 15 题。
    qms = list(re.finditer(r"(?<!\d)(4[1-9]|5[0-9]|60)\s*[.．、](?=\s*A\s*[.．、])", text))
    if len(qms) >= 15:
        body = text[max(0, qms[0].start() - 6000):qms[0].start()]
        previous = list(re.finditer(r"(?m)^\s*G\s*[.．、].*$", body))
        body = inline(body[previous[-1].end():] if previous else body)
        questions = []
        for j, match in enumerate(qms):
            number = int(match[1])
            end = qms[j + 1].start() if j + 1 < len(qms) else len(text)
            parsed = parse_options(text[match.end():end])
            if not parsed or number not in answers:
                questions = []
                break
            _, options = parsed
            questions.append({**options, "answer": answers[number]})
        if questions and len(body) > 100:
            for old, new in zip([int(m[1]) for m in qms], range(1, len(qms) + 1)):
                body = re.sub(rf"(?<!\d){old}(?!\d)", f"__{new}__", body, count=1)
            records.append({**base_record("cloze", title), "text": body, "question": questions, "qa_confidence": "Medium"})

    # 语法填空一般有 10 个答案，答案也可能是短语。
    grammar_start = re.search(r"(?m)^\s*61\s*[.．、]\s*_{2,}", text)
    if grammar_start:
        before = text[:grammar_start.start()]
        previous = list(re.finditer(r"(?m)^\s*60\s*[.．、].*$", before))
        lines = before[previous[-1].end():].splitlines() if previous else before.splitlines()
        start = 0
        for index, line in enumerate(lines):
            if len(re.findall(r"[A-Za-z]{2,}", line)) >= 5 and re.search(r"6[1-9]|70|\([A-Za-z]+\)", line):
                start = index
                break
        body = inline("\n".join(lines[start:]))
        for old, new in zip(range(61, 71), range(1, 11)):
            body = re.sub(rf"(?<!\d){old}(?!\d)", f"__{new}__", body, count=1)
        tail = text[grammar_start.start():]
        pairs = re.findall(r"(?<!\d)(6[1-9]|70)\s*[.．、]\s*(.*?)(?=\s*(?:6[1-9]|70)\s*[.．、]|$)", tail, re.S)
        grammar_answers = []
        for _, value in pairs[-10:]:
            value = re.split(r"\?{2,}|_{3,}", inline(value))[0].strip(" ?\t")
            value = re.sub(r"\s+70\s*[.．、].*$", "", value).strip()
            grammar_answers.append(value)
        if len(grammar_answers) == 10 and len(body) > 100:
            records.append({**base_record("grammar_fill", title), "text": body, "answer": grammar_answers, "qa_confidence": "Medium"})
    return records


def resource_stem(url):
    match = re.search(r"(\d+)\.html", url)
    if not match:
        raise ValueError(f"资源地址中没有编号：{url}")
    return match.group(1)


def download_and_extract(session, item, work_dir, sevenzip):
    """下载一个资源；已解包目录会直接复用。"""
    stem = resource_stem(item["url"])
    destination = work_dir / stem
    if destination.exists():
        return destination
    page = session.get(item["url"], timeout=30)
    page.raise_for_status()
    page.encoding = page.apparent_encoding
    soup = BeautifulSoup(page.text, "html.parser")
    link = next((a for a in soup.select("a[href]") if ".rar" in a["href"].lower() or ".zip" in a["href"].lower()), None)
    if not link:
        raise ValueError("页面没有 RAR/ZIP 下载链接")
    download_url = urljoin(item["url"], link["href"])
    response = session.get(download_url, headers={"Referer": item["url"]}, timeout=90)
    response.raise_for_status()
    if not response.content.startswith((b"Rar!", b"PK")):
        raise ValueError("下载内容不是 RAR/ZIP，已停止解包")
    suffix = ".zip" if response.content.startswith(b"PK") else ".rar"
    archive = work_dir / f"{stem}{suffix}"
    archive.write_bytes(response.content)
    completed = subprocess.run([sevenzip, "x", str(archive), f"-o{destination}", "-y"], capture_output=True, timeout=60)
    if completed.returncode:
        raise ValueError("7-Zip 解包失败")
    return destination


def save_results(records, failures, output_dir, target):
    output_dir.mkdir(parents=True, exist_ok=True)
    for kind, filename in OUTPUT_NAMES.items():
        (output_dir / filename).write_text(json.dumps(records[kind][:target], ensure_ascii=False, indent=2), encoding="utf-8")
    combined = [record for kind in OUTPUT_NAMES for record in records[kind][:target]]
    (output_dir / "dataset.json").write_text(json.dumps(combined, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "failures.json").write_text(json.dumps(failures, ensure_ascii=False, indent=2), encoding="utf-8")


def main(args):
    items = json.loads(Path(args.items).read_text(encoding="utf-8"))
    items = [item for item in items if "含听力" not in item["title"] and "mp3" not in item["title"]]
    if args.limit:
        items = items[:args.limit]
    work_dir = Path(args.work_dir)
    output_dir = Path(args.output_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    records = {kind: [] for kind in OUTPUT_NAMES}
    seen = {kind: set() for kind in OUTPUT_NAMES}
    failures = []
    session = requests.Session()
    session.headers["User-Agent"] = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131 Safari/537.36"

    for index, item in enumerate(items, 1):
        if all(len(values) >= args.target for values in records.values()):
            break
        try:
            folder = download_and_extract(session, item, work_dir, args.sevenzip)
            for doc in folder.rglob("*.doc"):
                completed = subprocess.run([args.antiword, str(doc)], capture_output=True, timeout=30)
                if completed.returncode:
                    continue
                text = completed.stdout.decode("utf-8", errors="replace")
                for record in parse_doc(text, item["title"]):
                    fingerprint = hashlib.sha256(re.sub(r"\s", "", record["text"]).encode()).hexdigest()
                    kind = record["type"]
                    if fingerprint not in seen[kind]:
                        seen[kind].add(fingerprint)
                        records[kind].append(record)
            print(index, item["title"], {kind: len(values) for kind, values in records.items()}, flush=True)
        except Exception as error:
            failures.append({"url": item["url"], "error": str(error)})
            print("FAIL", item["title"], error, flush=True)
        if index % 10 == 0:
            save_results(records, failures, output_dir, args.target)
        time.sleep(args.delay)
    save_results(records, failures, output_dir, args.target)
    print("FINAL", {kind: len(values[:args.target]) for kind, values in records.items()})


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", default="shijuan_items.json", help="资源列表 JSON")
    parser.add_argument("--work-dir", default="shijuan1_work", help="压缩包和解包文件缓存目录")
    parser.add_argument("--output-dir", default="data_shijuan1", help="JSON 输出目录")
    parser.add_argument("--sevenzip", default="7z", help="7-Zip 可执行文件路径")
    parser.add_argument("--antiword", default="antiword", help="Antiword 可执行文件路径")
    parser.add_argument("--target", type=int, default=200, help="每种题型的目标篇数")
    parser.add_argument("--limit", type=int, default=0, help="只处理前 N 个资源，0 表示不限制")
    parser.add_argument("--delay", type=float, default=0.8, help="资源之间的等待秒数")
    return parser


if __name__ == "__main__":
    main(build_parser().parse_args())
