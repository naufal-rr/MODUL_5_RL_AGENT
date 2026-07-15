from pathlib import Path


SAFE_ROOT = Path(__file__).resolve().parents[1]


def calculator(expression: str) -> str:
    """
    Tool kalkulator sederhana.
    Hanya mengizinkan karakter matematika aman.
    """
    allowed_chars = "0123456789+-*/(). "
    
    if not all(char in allowed_chars for char in expression):
        return "Error: ekspresi mengandung karakter yang tidak diizinkan."

    try:
        result = eval(expression, {"__builtins__": {}})
        return f"Hasil perhitungan {expression} = {result}"
    except Exception as error:
        return f"Error saat menghitung: {error}"


def make_todo(task_text: str) -> str:
    """
    Tool untuk membuat daftar tugas sederhana dari teks.
    """
    parts = task_text.replace(" dan ", ",").split(",")
    tasks = [part.strip() for part in parts if part.strip()]

    if not tasks:
        return "Tidak ada tugas yang bisa dibuat."

    output = ["Daftar tugas:"]
    for index, task in enumerate(tasks, start=1):
        output.append(f"{index}. {task}")

    return "\n".join(output)


def summarize_text(text: str) -> str:
    """
    Tool ringkasan sederhana.
    Mengambil dua kalimat pertama sebagai ringkasan.
    """
    sentences = text.replace("!", ".").replace("?", ".").split(".")
    clean_sentences = [s.strip() for s in sentences if s.strip()]

    if not clean_sentences:
        return "Tidak ada teks yang bisa diringkas."

    summary = ". ".join(clean_sentences[:2])

    return f"Ringkasan: {summary}."


def list_files(relative_folder: str = ".") -> str:
    """
    Tool untuk melihat daftar file dalam folder project.
    Dibatasi agar tetap berada di folder project.
    """
    target = (SAFE_ROOT / relative_folder).resolve()

    if not str(target).startswith(str(SAFE_ROOT)):
        return "Error: akses folder di luar project tidak diizinkan."

    if not target.exists():
        return f"Folder tidak ditemukan: {relative_folder}"

    if not target.is_dir():
        return f"Path bukan folder: {relative_folder}"

    items = sorted(target.iterdir())

    if not items:
        return "Folder kosong."

    output = [f"Isi folder {relative_folder}:"]
    for item in items:
        item_type = "folder" if item.is_dir() else "file"
        output.append(f"- {item.name} ({item_type})")

    return "\n".join(output)