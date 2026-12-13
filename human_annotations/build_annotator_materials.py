"""
Распределение инструкций из jsonl-файла по N разметчикам без повтора
и создание Excel-файла с отдельным листом для каждого разметчика.

ЗАПУСК:
    # по умолчанию читает own_increment.jsonl из текущей папки,
    # пишет annotator_materials.xlsx и annotations_assignment.csv туда же:
    python build_annotator_materials.py

    # явные пути и параметры:
    python build_annotator_materials.py \
        --input  own_increment.jsonl \
        --output annotator_materials.xlsx \
        --annotators 5 \
        --seed 42 \
        --prefix A

ПАРАМЕТРЫ:
    --input       путь к jsonl (по умолчанию own_increment.jsonl)
    --output      путь к итоговому xlsx (по умолчанию annotator_materials.xlsx)
    --assignment  путь к csv-отчёту назначений (по умолчанию annotations_assignment.csv);
                  передайте пустую строку --assignment "" чтобы не создавать
    --annotators  число разметчиков (по умолчанию 5)
    --prefix      префикс имён листов (по умолчанию "A" → A1, A2, ...)
    --seed        seed генератора случайных (по умолчанию 42) — детерминированно

ТРЕБОВАНИЯ К jsonl: каждая строка — объект с полями
    id, instruction, output_1, output_2
    (поля category, generator_1, generator_2, dataset опциональны, category
     используется для стратификации, если есть).
"""

import argparse
import csv
import json
import random
import sys
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

# Колонки листа разметчика (как в примере)
DISPLAY_COLUMNS = [
    "id",
    "Порядок показа",
    "Инструкция",
    "Первый показанный ответ",
    "Второй показанный ответ",
    "Первый показанный ответ — это",
    "Второй показанный ответ — это",
    "Ваша метка"
]


def load_records(path: Path):
    """Читаем jsonl и валидируем обязательные поля."""
    required = {"id", "instruction", "output_1", "output_2"}
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"Ошибка JSON в {path}:{line_no}: {exc}")
            missing = required - set(rec)
            if missing:
                raise SystemExit(
                    f"Запись id={rec.get('id')} (строка {line_no}) без полей: {missing}"
                )
            records.append(rec)
    if not records:
        raise SystemExit(f"Файл {path} пуст или не содержит записей.")
    return records


# Распределение без повтора + баланс порядка показа
def assign(records, n_annotators: int, prefix: str, seed: int):
    """
    Возвращает список {id, annotator, order}: каждая запись — ровно одному
    разметчику (без повтора). Стратифицированный round-robin по категориям
    (если поле category есть) — у разметчиков получается сопоставимый набор
    категорий. Порядок показа сбалансирован: половина A-first, половина B-first
    внутри каждого разметчика, перемешано.
    """
    rng = random.Random(seed)
    annotator_names = [f"{prefix}{i}" for i in range(1, n_annotators + 1)]

    # Группируем по категории и делаем shuffle внутри каждой из них
    by_cat = {}
    for rec in records:
        by_cat.setdefault(rec.get("category", "other"), []).append(rec["id"])
    for cat in by_cat:
        rng.shuffle(by_cat[cat])

    # Round-robin по категориям: каждая запись -> ровно одному разметчику
    per_annotator = {name: [] for name in annotator_names}
    global_idx = 0
    for cat in sorted(by_cat):
        for oid in by_cat[cat]:
            name = annotator_names[global_idx % n_annotators]
            per_annotator[name].append(oid)
            global_idx += 1

    # Назначения + сбалансированный порядок показа
    assignments = []
    for name in annotator_names:
        ids = per_annotator[name]
        n = len(ids)
        half = n // 2
        orders = ["A-first"] * half + ["B-first"] * (n - half)
        rng.shuffle(orders)
        name_orders = dict(zip(ids, orders))
        for oid in ids:
            assignments.append(
                {"id": oid, "annotator": name, "order": name_orders[oid]}
            )

    return assignments, annotator_names


# Сборка строк листа
def build_rows(records, assignments):
    """Соединяем записи с назначениями и строим строки для листа."""
    by_id = {r["id"]: r for r in records}
    rows = []
    for a in assignments:
        rec = by_id[a["id"]]
        if a["order"] == "A-first":
            first_text, second_text = rec["output_1"], rec["output_2"]
            first_label, second_label = "output_1 (A)", "output_2 (B)"
        else:  # B-first
            first_text, second_text = rec["output_2"], rec["output_1"]
            first_label, second_label = "output_2 (B)", "output_1 (A)"
        rows.append({
            "id": rec["id"],
            "Порядок показа": a["order"],
            "Инструкция": rec["instruction"],
            "Первый показанный ответ": first_text,
            "Второй показанный ответ": second_text,
            "Первый показанный ответ — это": first_label,
            "Второй показанный ответ — это": second_label,
            "Ваша метка": "",
            "_annotator": a["annotator"],
        })
    return rows


# Оформление листа
def style_sheet(ws):
    """Форматирование итоговой эксель таблицы."""
    header_font = Font(name="Calibri", size=11, bold=True)

    for col_idx, col_name in enumerate(DISPLAY_COLUMNS, start=1):
        cell = ws.cell(row=1, column=col_idx, value=col_name)
        cell.font = header_font
    ws.row_dimensions[1].height = 30

    widths = {
        "A": 10, "B": 14, "C": 46, "D": 60, "E": 60,
        "F": 22, "G": 22, "H": 14, "I": 12,
    }
    for col_letter, w in widths.items():
        ws.column_dimensions[col_letter].width = w

    wrap_align = Alignment(horizontal="left", vertical="top", wrap_text=True)
    center_align = Alignment(horizontal="center", vertical="top", wrap_text=True)
    body_font = Font(name="Calibri", size=11)

    center_cols = {1, 2, 6, 7, 8}  # id, Порядок, метки-источники, Ваша метка
    for r in range(2, ws.max_row + 1):
        for c in range(1, len(DISPLAY_COLUMNS) + 1):
            cell = ws.cell(row=r, column=c)
            cell.font = body_font
            cell.alignment = center_align if c in center_cols else wrap_align

    ws.freeze_panes = "A2"


# main
def main():
    parser = argparse.ArgumentParser(
        description="Распределение инструкций из jsonl по разметчикам без повтора "
                    "и создание xlsx с листом на каждого разметчика.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", default="own_increment.jsonl",
                        help="путь к входному jsonl")
    parser.add_argument("--output", default="annotator_materials.xlsx",
                        help="путь к итоговому xlsx")
    parser.add_argument("--assignment", default="annotations_assignment.csv",
                        help="путь к csv-отчёту назначений (пустая строка = не создавать)")
    parser.add_argument("--annotators", type=int, default=5,
                        help="число разметчиков")
    parser.add_argument("--prefix", default="A",
                        help="префикс имён листов (A → A1, A2, ...)")
    parser.add_argument("--seed", type=int, default=42,
                        help="seed генератора случайных")
    args = parser.parse_args()

    if args.annotators < 1:
        parser.error("--annotators должен быть >= 1")

    input_path = Path(args.input)
    output_path = Path(args.output)
    if not input_path.exists():
        parser.error(f"входной файл не найден: {input_path}")

    records = load_records(input_path)
    print(f"Загружено записей: {len(records)}  из {input_path}")

    assignments, annotator_names = assign(
        records, args.annotators, args.prefix, args.seed
    )

    rows = build_rows(records, assignments)

    # csv файл с итоговым распределением разметки
    if args.assignment:
        csv_path = Path(args.assignment)
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "annotator", "order"])
            for a in sorted(assignments, key=lambda x: (x["annotator"], x["id"])):
                writer.writerow([a["id"], a["annotator"], a["order"]])
        print(f"Сохранен mapping назначений: {csv_path}")

    # Excel: один лист на разметчика
    wb = Workbook()
    wb.properties.creator = "Z.ai"
    wb.remove(wb.active)  # удаляем дефолтный лист

    for name in annotator_names:
        sheet_rows = [r for r in rows if r["_annotator"] == name]
        sheet_rows.sort(key=lambda r: str(r["id"]))

        ws = wb.create_sheet(title=str(name)[:31])
        for col_idx, col_name in enumerate(DISPLAY_COLUMNS, start=1):
            ws.cell(row=1, column=col_idx, value=col_name)
        for r_offset, row in enumerate(sheet_rows, start=2):
            for col_idx, col_name in enumerate(DISPLAY_COLUMNS, start=1):
                ws.cell(row=r_offset, column=col_idx, value=row[col_name])
        style_sheet(ws)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(output_path)
    print(f"\nСоздан Excel-файл: {output_path}")
    print(f"Листы разметчиков: {wb.sheetnames}")


if __name__ == "__main__":
    main()
