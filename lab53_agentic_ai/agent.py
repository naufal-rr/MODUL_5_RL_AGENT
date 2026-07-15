from pathlib import Path
from datetime import datetime

from tools import calculator, make_todo, summarize_text, list_files


CURRENT_DIR = Path(__file__).resolve().parent
LOG_DIR = CURRENT_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)


def choose_tool(user_task: str):
    """
    Agent memilih tool berdasarkan kata kunci.
    """
    text = user_task.lower()

    if any(word in text for word in ["hitung", "calculate", "berapa", "+", "-", "*", "/"]):
        return "calculator"

    if any(word in text for word in ["todo", "tugas", "daftar kerja", "rencana"]):
        return "todo"

    if any(word in text for word in ["ringkas", "summary", "rangkum"]):
        return "summary"

    if any(word in text for word in ["lihat file", "daftar file", "folder", "isi folder"]):
        return "file_list"

    return "general"


def extract_calculation(user_task: str):
    """
    Mengambil ekspresi matematika dari input user.
    """
    allowed_chars = "0123456789+-*/(). "
    expression = "".join(char for char in user_task if char in allowed_chars)
    return expression.strip()


def run_agent(user_task: str):
    """
    Menjalankan alur agent:
    Plan → Act → Observe → Reflect.
    """
    log_lines = []
    log_lines.append("=== AGENTIC AI LOG ===")
    log_lines.append(f"Waktu: {datetime.now()}")
    log_lines.append(f"Tugas user: {user_task}")
    log_lines.append("")

    # PLAN
    selected_tool = choose_tool(user_task)
    log_lines.append("[PLAN]")
    log_lines.append(f"Agent memahami tugas dan memilih tool: {selected_tool}")
    log_lines.append("")

    # ACT
    log_lines.append("[ACT]")

    if selected_tool == "calculator":
        expression = extract_calculation(user_task)
        log_lines.append(f"Menjalankan calculator dengan ekspresi: {expression}")
        observation = calculator(expression)

    elif selected_tool == "todo":
        log_lines.append("Menjalankan todo tool.")
        observation = make_todo(user_task)

    elif selected_tool == "summary":
        log_lines.append("Menjalankan summary tool.")
        cleaned_text = (
            user_task
            .replace("ringkas", "")
            .replace("rangkum", "")
            .replace("summary", "")
            .strip()
        )
        observation = summarize_text(cleaned_text)

    elif selected_tool == "file_list":
        log_lines.append("Menjalankan file_list tool.")
        observation = list_files(".")

    else:
        log_lines.append("Tidak ada tool khusus yang cocok.")
        observation = (
            "Agent tidak memilih tool khusus. "
            "Tugas ini dijawab dengan respons umum."
        )

    log_lines.append("")

    # OBSERVE
    log_lines.append("[OBSERVE]")
    log_lines.append(observation)
    log_lines.append("")

    # REFLECT
    log_lines.append("[REFLECT]")

    if selected_tool == "general":
        final_answer = (
            "Saya belum memiliki tool khusus untuk tugas tersebut. "
            "Namun, agent berhasil mengenali bahwa tugas tidak termasuk kalkulasi, todo, ringkasan, atau daftar file."
        )
    else:
        final_answer = (
            "Agent berhasil memilih tool yang sesuai, menjalankan aksi, "
            "mengamati hasil, lalu menyusun jawaban akhir."
        )

    log_lines.append(final_answer)
    log_lines.append("")

    log_text = "\n".join(log_lines)

    log_file = LOG_DIR / "agent_run_log.txt"
    with open(log_file, "w", encoding="utf-8") as file:
        file.write(log_text)

    return log_text, log_file


def main():
    print("=" * 60)
    print("LAB 5.3 - Local Agentic AI")
    print("=" * 60)
    print("Contoh perintah:")
    print("- hitung 12 * (8 + 2)")
    print("- buat todo belajar RL, membuat laporan, screenshot hasil")
    print("- ringkas Reinforcement Learning adalah metode belajar dari reward. Agent mencoba aksi dan memperbaiki kebijakan.")
    print("- lihat file project")
    print("=" * 60)

    user_task = input("\nMasukkan tugas untuk agent: ")

    result, log_file = run_agent(user_task)

    print("\n" + result)
    print(f"Log agent disimpan di: {log_file}")


if __name__ == "__main__":
    main()