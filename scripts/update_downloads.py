import json
import urllib.request
from pathlib import Path

MODELS = {
    "2s_official": "Dcode-AI/SAMBA-2s",
    "100s_official": "Dcode-AI/SAMBA-100s",
    "2s_braindecode": "braindecode/samba-2s-pretrained",
    "100s_braindecode": "braindecode/samba-100s-pretrained",
}


def get_downloads(repo):
    url = (
        f"https://huggingface.co/api/models/{repo}"
        "?expand%5B%5D=downloadsAllTime"
    )

    with urllib.request.urlopen(url, timeout=30) as response:
        data = json.load(response)

    return int(data["downloadsAllTime"])


counts = {
    name: get_downloads(repo)
    for name, repo in MODELS.items()
}

total_2s = counts["2s_official"] + counts["2s_braindecode"]
total_100s = counts["100s_official"] + counts["100s_braindecode"]
total_all = total_2s + total_100s

output = Path("badges")
output.mkdir(exist_ok=True)


def save_badge(filename, label, count):
    badge = {
        "schemaVersion": 1,
        "label": label,
        "message": f"{count:,}",
        "color": "brightgreen",
    }

    (output / filename).write_text(
        json.dumps(badge, indent=2) + "\n"
    )


save_badge("downloads-2s.json", "Total Downloads", total_2s)
save_badge("downloads-100s.json", "Total Downloads", total_100s)
save_badge("downloads-all.json", "SAMBA Total Downloads", total_all)

print("SAMBA-2s:", total_2s)
print("SAMBA-100s:", total_100s)
print("SAMBA Total:", total_all)