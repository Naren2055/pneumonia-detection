import json
import pathlib
import re


def main() -> None:
    p = pathlib.Path("A. Narendrababu_S_PneumoniaDetection_Interim.ipynb")
    nb = json.loads(p.read_text(encoding="utf-8"))
    texts = []
    for c in nb["cells"]:
        if c.get("cell_type") != "code":
            continue
        for o in c.get("outputs", []):
            if "text" in o:
                t = o["text"]
                texts.append("".join(t) if isinstance(t, list) else t)
            if o.get("output_type") == "execute_result" and "text/plain" in o.get("data", {}):
                t = o["data"]["text/plain"]
                texts.append("".join(t) if isinstance(t, list) else t)

    alltxt = "\n".join(texts)
    acc = re.search(r"Accuracy:\s*([0-9.]+)", alltxt)
    aucm = re.search(r"ROC-AUC:\s*([0-9.]+)", alltxt)
    print("ACCURACY", acc.group(1) if acc else "NA")
    print("ROC_AUC", aucm.group(1) if aucm else "NA")
    for line in alltxt.splitlines():
        if (
            line.startswith("Train patients:")
            or line.startswith("train {")
            or line.startswith("val {")
            or line.startswith("test {")
            or line.startswith("Per-class precision/recall/F1:")
        ):
            print(line)


if __name__ == "__main__":
    main()

