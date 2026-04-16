#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
centralized_management.py

PyQt6 GUI tool for sequentially executing commands on multiple lab computers via SSH.

Features:
- Load machines from $HOME/lab_computers.yaml
- Show remote host list
- Execute commands one host at a time
- Support interactive input for sudo/password/yes prompts
- Interactive input is NOT printed to the GUI output or log
- Dry-run preview
- Per-host success/failure status
- Automatic log saving
- Manual log saving

Dependencies:
    sudo apt install python3-pyqt6 python3-yaml openssh-client

Example YAML:

machines:
  - name: lab01
    host: lab01.local
    user: hiroki
    port: 22

  - name: lab02
    host: lab02.local
    user: hiroki
    port: 22

  - lab03.local
"""

from __future__ import annotations

import os
import sys
import shlex
import queue
import signal
import selectors
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional, List, Any, Dict

import yaml

from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QApplication,
    QWidget,
    QPushButton,
    QTextEdit,
    QLineEdit,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QVBoxLayout,
    QHBoxLayout,
    QMessageBox,
    QSplitter,
    QGroupBox,
    QFileDialog,
)


@dataclass
class Machine:
    name: str
    host: str
    user: Optional[str] = None
    port: int = 22

    def ssh_target(self) -> str:
        if self.user:
            return f"{self.user}@{self.host}"
        return self.host

    def display_name(self) -> str:
        if self.user:
            return f"{self.name} ({self.user}@{self.host}:{self.port})"
        return f"{self.name} ({self.host}:{self.port})"


def parse_machine_entry(entry: Any) -> Machine:
    if isinstance(entry, str):
        return Machine(name=entry, host=entry)

    if isinstance(entry, dict):
        host = entry.get("host")
        if not host:
            raise ValueError(f"Machine entry lacks 'host': {entry}")

        name = entry.get("name", host)
        user = entry.get("user", None)
        port = int(entry.get("port", 22))

        return Machine(name=name, host=host, user=user, port=port)

    raise ValueError(f"Invalid machine entry: {entry}")


def load_config(path: str) -> List[Machine]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if data is None:
        raise ValueError("Configuration file is empty.")

    if isinstance(data, list):
        entries = data
    elif isinstance(data, dict):
        entries = data.get("machines")
        if entries is None:
            raise ValueError("YAML must contain a 'machines' key.")
    else:
        raise ValueError("Invalid YAML structure.")

    if not isinstance(entries, list):
        raise ValueError("'machines' must be a list.")

    machines = [parse_machine_entry(e) for e in entries]

    if not machines:
        raise ValueError("No machines found in configuration.")

    return machines


class SSHExecutionWorker(QThread):
    output = pyqtSignal(str)
    machine_started = pyqtSignal(str)
    machine_finished = pyqtSignal(str, int)
    all_finished = pyqtSignal(dict)
    error = pyqtSignal(str)

    def __init__(self, machines: List[Machine], command: str):
        super().__init__()
        self.machines = machines
        self.command = command
        self._stop_requested = False
        self._input_queue: queue.Queue[str] = queue.Queue()
        self._current_process: Optional[subprocess.Popen] = None
        self.results: Dict[str, int] = {}

    def request_stop(self) -> None:
        self._stop_requested = True

        proc = self._current_process
        if proc and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass

    def send_input(self, text: str) -> None:
        self._input_queue.put(text)

    def run(self) -> None:
        for machine in self.machines:
            machine_name = machine.display_name()

            if self._stop_requested:
                self.results[machine_name] = 130
                break

            self.machine_started.emit(machine_name)
            self.output.emit("\n" + "=" * 88 + "\n")
            self.output.emit(f"[START] {machine_name}\n")
            self.output.emit("=" * 88 + "\n")

            exit_code = self._run_command_on_machine(machine)
            self.results[machine_name] = exit_code

            self.output.emit("\n")
            self.output.emit(f"[FINISH] {machine_name} exit_code={exit_code}\n")
            self.machine_finished.emit(machine_name, exit_code)

            if self._stop_requested:
                break

        self.all_finished.emit(self.results)

    def _run_command_on_machine(self, machine: Machine) -> int:
        remote_command = f"bash -lc {shlex.quote(self.command)}"

        ssh_cmd = [
            "ssh",
            "-tt",
            "-p",
            str(machine.port),
            machine.ssh_target(),
            remote_command,
        ]

        self.output.emit(f"$ {' '.join(shlex.quote(x) for x in ssh_cmd)}\n\n")

        try:
            proc = subprocess.Popen(
                ssh_cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                universal_newlines=True,
                preexec_fn=os.setsid if os.name == "posix" else None,
            )
        except Exception as e:
            self.error.emit(f"Failed to start ssh for {machine.display_name()}: {e}")
            return 255

        self._current_process = proc

        selector = selectors.DefaultSelector()

        if proc.stdout:
            selector.register(proc.stdout, selectors.EVENT_READ, "stdout")
        if proc.stderr:
            selector.register(proc.stderr, selectors.EVENT_READ, "stderr")

        try:
            while proc.poll() is None:
                if self._stop_requested:
                    self._terminate_process(proc)
                    return 130

                self._flush_pending_input(proc)

                events = selector.select(timeout=0.1)
                for key, _ in events:
                    stream = key.fileobj

                    try:
                        line = stream.readline()
                    except Exception:
                        continue

                    if line:
                        self.output.emit(line)

            self._flush_pending_input(proc)

            for stream in (proc.stdout, proc.stderr):
                if stream:
                    try:
                        remaining = stream.read()
                        if remaining:
                            self.output.emit(remaining)
                    except Exception:
                        pass

            return int(proc.returncode or 0)

        finally:
            try:
                selector.close()
            except Exception:
                pass

            self._current_process = None

    def _flush_pending_input(self, proc: subprocess.Popen) -> None:
        if not proc.stdin:
            return

        while True:
            try:
                text = self._input_queue.get_nowait()
            except queue.Empty:
                break

            try:
                proc.stdin.write(text + "\n")
                proc.stdin.flush()

                # Important:
                # Do NOT log the actual input text.
                # It may contain sudo passwords or other sensitive values.
                self.output.emit("\n[LOCAL INPUT SENT]\n")

            except Exception as e:
                self.error.emit(f"Failed to send input: {e}")
                break

    def _terminate_process(self, proc: subprocess.Popen) -> None:
        try:
            if os.name == "posix":
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            else:
                proc.terminate()
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass


class CentralizedManagementGUI(QWidget):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("Centralized Lab Computer Management")
        self.resize(1200, 800)

        self.config_path = os.path.join(os.path.expanduser("~"), "lab_computers.yaml")
        self.log_dir = Path.home() / "lab_management_logs"
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.machines: List[Machine] = []
        self.worker: Optional[SSHExecutionWorker] = None
        self.status_items: Dict[str, QListWidgetItem] = {}
        self.current_log_path: Optional[Path] = None

        self._build_ui()

    def _build_ui(self) -> None:
        main_layout = QVBoxLayout()

        top_layout = QHBoxLayout()

        self.config_label = QLabel(f"Configuration: {self.config_path}")
        self.load_button = QPushButton("Load Configuration")
        self.load_button.clicked.connect(self.load_configuration)

        self.dry_run_button = QPushButton("Dry Run")
        self.dry_run_button.clicked.connect(self.show_dry_run)

        self.save_log_button = QPushButton("Save Log")
        self.save_log_button.clicked.connect(self.save_log_manually)

        top_layout.addWidget(self.config_label)
        top_layout.addStretch()
        top_layout.addWidget(self.load_button)
        top_layout.addWidget(self.dry_run_button)
        top_layout.addWidget(self.save_log_button)

        main_layout.addLayout(top_layout)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        left_panel = QGroupBox("Remote Hosts / Status")
        left_layout = QVBoxLayout()
        self.machine_list = QListWidget()
        left_layout.addWidget(self.machine_list)
        left_panel.setLayout(left_layout)

        right_panel = QGroupBox("Commands and Output")
        right_layout = QVBoxLayout()

        right_layout.addWidget(QLabel("Commands:"))
        self.command_edit = QTextEdit()
        self.command_edit.setPlaceholderText(
            "Example:\n"
            "sudo apt update\n"
            "sudo apt install -y git wget curl openssh-client openssh-server "
            "vlc zip unzip unrar imagemagick ffmpeg python3-dev python3-pip python3-venv\n"
        )
        self.command_edit.setFixedHeight(160)
        right_layout.addWidget(self.command_edit)

        button_layout = QHBoxLayout()

        self.execute_button = QPushButton("Execute")
        self.execute_button.clicked.connect(self.execute_commands)

        self.stop_button = QPushButton("Stop")
        self.stop_button.clicked.connect(self.stop_execution)
        self.stop_button.setEnabled(False)

        button_layout.addWidget(self.execute_button)
        button_layout.addWidget(self.stop_button)
        button_layout.addStretch()

        right_layout.addLayout(button_layout)

        right_layout.addWidget(QLabel("Interactive Input to Current Host:"))

        input_layout = QHBoxLayout()

        self.input_line = QLineEdit()
        self.input_line.setPlaceholderText(
            "Type password, yes, y, or other input, then press Send Input."
        )
        self.input_line.returnPressed.connect(self.send_interactive_input)

        self.send_input_button = QPushButton("Send Input")
        self.send_input_button.clicked.connect(self.send_interactive_input)
        self.send_input_button.setEnabled(False)

        input_layout.addWidget(self.input_line)
        input_layout.addWidget(self.send_input_button)

        right_layout.addLayout(input_layout)

        right_layout.addWidget(QLabel("Output:"))
        self.output_edit = QTextEdit()
        self.output_edit.setReadOnly(True)
        right_layout.addWidget(self.output_edit)

        right_panel.setLayout(right_layout)

        splitter.addWidget(left_panel)
        splitter.addWidget(right_panel)
        splitter.setSizes([360, 840])

        main_layout.addWidget(splitter)
        self.setLayout(main_layout)

    def append_output(self, text: str) -> None:
        self.output_edit.moveCursor(self.output_edit.textCursor().MoveOperation.End)
        self.output_edit.insertPlainText(text)
        self.output_edit.moveCursor(self.output_edit.textCursor().MoveOperation.End)

    def load_configuration(self) -> None:
        try:
            self.machines = load_config(self.config_path)
        except Exception as e:
            QMessageBox.critical(self, "Configuration Error", str(e))
            return

        self.machine_list.clear()
        self.status_items.clear()

        for machine in self.machines:
            display_name = machine.display_name()
            item = QListWidgetItem(f"[NOT RUN] {display_name}")
            self.machine_list.addItem(item)
            self.status_items[display_name] = item

        self.append_output(f"[CONFIG] Loaded {len(self.machines)} machine(s).\n")

    def show_dry_run(self) -> None:
        if not self.machines:
            QMessageBox.warning(self, "No Machines", "Please load configuration first.")
            return

        command = self.command_edit.toPlainText().strip()
        if not command:
            QMessageBox.warning(self, "No Command", "Please enter commands first.")
            return

        preview_lines = []
        preview_lines.append("[DRY RUN]")
        preview_lines.append("The following commands would be executed sequentially.")
        preview_lines.append("")
        preview_lines.append(f"Configuration: {self.config_path}")
        preview_lines.append(f"Number of machines: {len(self.machines)}")
        preview_lines.append("")
        preview_lines.append("Commands:")
        preview_lines.append("-" * 80)
        preview_lines.append(command)
        preview_lines.append("-" * 80)
        preview_lines.append("")
        preview_lines.append("Remote execution plan:")

        for index, machine in enumerate(self.machines, start=1):
            remote_command = f"bash -lc {shlex.quote(command)}"
            ssh_cmd = [
                "ssh",
                "-tt",
                "-p",
                str(machine.port),
                machine.ssh_target(),
                remote_command,
            ]
            preview_lines.append("")
            preview_lines.append(f"{index}. {machine.display_name()}")
            preview_lines.append("   " + " ".join(shlex.quote(x) for x in ssh_cmd))

        preview_text = "\n".join(preview_lines) + "\n"

        self.output_edit.clear()
        self.append_output(preview_text)

    def execute_commands(self) -> None:
        if not self.machines:
            QMessageBox.warning(self, "No Machines", "Please load configuration first.")
            return

        command = self.command_edit.toPlainText().strip()
        if not command:
            QMessageBox.warning(self, "No Command", "Please enter commands to execute.")
            return

        self.output_edit.clear()
        self.current_log_path = self._make_log_path()

        self.append_output("[SESSION START]\n")
        self.append_output(f"Started at: {datetime.now().isoformat(timespec='seconds')}\n")
        self.append_output(f"Log file: {self.current_log_path}\n")
        self.append_output(f"Configuration: {self.config_path}\n")
        self.append_output(f"Machines: {len(self.machines)}\n")
        self.append_output("\n[COMMANDS]\n")
        self.append_output(command + "\n")

        for machine in self.machines:
            display_name = machine.display_name()
            item = self.status_items.get(display_name)
            if item:
                item.setText(f"[PENDING] {display_name}")

        self.worker = SSHExecutionWorker(self.machines, command)
        self.worker.output.connect(self.append_output)
        self.worker.error.connect(self.show_worker_error)
        self.worker.machine_started.connect(self.on_machine_started)
        self.worker.machine_finished.connect(self.on_machine_finished)
        self.worker.all_finished.connect(self.on_all_finished)

        self.execute_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.send_input_button.setEnabled(True)
        self.load_button.setEnabled(False)
        self.dry_run_button.setEnabled(False)

        self.worker.start()

    def stop_execution(self) -> None:
        if self.worker:
            self.append_output("\n[LOCAL] Stop requested.\n")
            self.worker.request_stop()

    def send_interactive_input(self) -> None:
        text = self.input_line.text()

        if not text:
            return

        if self.worker:
            self.worker.send_input(text)
            self.input_line.clear()
        else:
            QMessageBox.warning(
                self,
                "No Active Execution",
                "There is no active SSH session."
            )

    def show_worker_error(self, message: str) -> None:
        self.append_output(f"\n[ERROR] {message}\n")

    def on_machine_started(self, display_name: str) -> None:
        item = self.status_items.get(display_name)
        if item:
            item.setText(f"[RUNNING] {display_name}")

        self.append_output(f"\n[LOCAL] Running on {display_name}\n")

    def on_machine_finished(self, display_name: str, exit_code: int) -> None:
        item = self.status_items.get(display_name)

        if exit_code == 0:
            status = "SUCCESS"
        elif exit_code == 130:
            status = "STOPPED"
        else:
            status = "FAILED"

        if item:
            item.setText(f"[{status}] {display_name} exit={exit_code}")

        self.append_output(f"[LOCAL] Finished {display_name} with exit code {exit_code}\n")

    def on_all_finished(self, results: Dict[str, int]) -> None:
        self.append_output("\n" + "=" * 88 + "\n")
        self.append_output("[SUMMARY]\n")
        self.append_output("=" * 88 + "\n")

        success = []
        failed = []
        stopped = []
        not_run = []

        for machine in self.machines:
            display_name = machine.display_name()
            code = results.get(display_name)

            if code is None:
                not_run.append(display_name)
                self.append_output(f"[NOT RUN] {display_name}\n")
                continue

            if code == 0:
                success.append(display_name)
                self.append_output(f"[SUCCESS] {display_name}\n")
            elif code == 130:
                stopped.append(display_name)
                self.append_output(f"[STOPPED] {display_name}\n")
            else:
                failed.append(display_name)
                self.append_output(f"[FAILED]  {display_name} exit={code}\n")

        self.append_output("\n")
        self.append_output(f"Success: {len(success)}\n")
        self.append_output(f"Failed : {len(failed)}\n")
        self.append_output(f"Stopped: {len(stopped)}\n")
        self.append_output(f"Not run: {len(not_run)}\n")
        self.append_output(f"Total  : {len(self.machines)}\n")
        self.append_output("\n[SESSION END]\n")
        self.append_output(f"Ended at: {datetime.now().isoformat(timespec='seconds')}\n")

        saved_path = self.save_log_automatically()
        if saved_path:
            self.append_output(f"\n[LOG SAVED] {saved_path}\n")

            # Save again so that the "[LOG SAVED]" line itself is included.
            try:
                saved_path.write_text(self.output_edit.toPlainText(), encoding="utf-8")
            except Exception:
                pass

        self.execute_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.send_input_button.setEnabled(False)
        self.load_button.setEnabled(True)
        self.dry_run_button.setEnabled(True)

        self.worker = None

    def _make_log_path(self) -> Path:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return self.log_dir / f"lab_management_{timestamp}.log"

    def save_log_automatically(self) -> Optional[Path]:
        if self.current_log_path is None:
            self.current_log_path = self._make_log_path()

        try:
            self.current_log_path.write_text(
                self.output_edit.toPlainText(),
                encoding="utf-8"
            )
            return self.current_log_path
        except Exception as e:
            QMessageBox.warning(
                self,
                "Log Save Error",
                f"Failed to save log:\n{e}"
            )
            return None

    def save_log_manually(self) -> None:
        default_path = self._make_log_path()

        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Log",
            str(default_path),
            "Log Files (*.log);;Text Files (*.txt);;All Files (*)",
        )

        if not file_path:
            return

        try:
            Path(file_path).write_text(
                self.output_edit.toPlainText(),
                encoding="utf-8"
            )
        except Exception as e:
            QMessageBox.critical(self, "Log Save Error", str(e))
            return

        QMessageBox.information(
            self,
            "Log Saved",
            f"Log saved to:\n{file_path}"
        )


def main() -> None:
    app = QApplication(sys.argv)
    window = CentralizedManagementGUI()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
