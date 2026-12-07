"""Operator UI for the automatic gyro-based backlash calibration controller."""

from __future__ import annotations

from collections.abc import Callable

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QCloseEvent
from PyQt6.QtWidgets import (
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from navmin.backlash_calibration import BacklashCalibrationRuntime
from navmin.backlash_runtime import BacklashCalibrationState
from navmin.concurrency import LatestValue


class BacklashCalibrationWindow(QWidget):
    """Thin presentation over the non-Qt automatic calibration controller."""

    def __init__(
        self,
        *,
        owner: QWidget,
        runtime: BacklashCalibrationRuntime,
        states: LatestValue[BacklashCalibrationState],
        start_calibration: Callable[[float], bool],
        cancel_calibration: Callable[[str], None],
        max_test_angle_deg: float,
        motion_calibration_active: Callable[[], bool],
        start_timer: bool = True,
    ) -> None:
        super().__init__(owner, Qt.WindowType.Tool)
        self._runtime = runtime
        self._states = states
        self._start_calibration = start_calibration
        self._cancel_calibration = cancel_calibration
        self._motion_calibration_active = motion_calibration_active

        self.setWindowTitle("NavMin — автоматическая калибровка люфта")
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)
        self.resize(560, 410)

        layout = QVBoxLayout(self)
        note = QLabel(
            "После запуска NavMin заново измеряет неподвижное смещение GY-85, "
            "затем автоматически выполняет короткие движения X/Y. "
            "Во время процедуры ручное управление, смена режима, MOTOR OFF, "
            "Emergency, потеря IMU и закрытие приложения немедленно прерывают "
            "калибровку."
        )
        note.setWordWrap(True)
        layout.addWidget(note)

        settings = QGroupBox("Параметры")
        form = QFormLayout(settings)
        self.angle_input = QDoubleSpinBox()
        maximum = max(0.01, float(max_test_angle_deg))
        self.angle_input.setRange(min(0.05, maximum), maximum)
        self.angle_input.setSingleStep(min(0.05, maximum))
        self.angle_input.setDecimals(2)
        self.angle_input.setValue(min(5.0, maximum))
        self.angle_input.setSuffix("° на шаг")
        form.addRow("Тестовый ход", self.angle_input)
        layout.addWidget(settings)

        self.status_label = QLabel()
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        self.progress_label = QLabel()
        self.progress_label.setWordWrap(True)
        layout.addWidget(self.progress_label)

        self.profile_label = QLabel()
        self.profile_label.setWordWrap(True)
        layout.addWidget(self.profile_label)

        self.start_button = QPushButton("Начать автоматическую калибровку")
        self.start_button.clicked.connect(self._start)
        self.cancel_button = QPushButton("Остановить калибровку")
        self.cancel_button.clicked.connect(self._cancel)
        layout.addWidget(self.start_button)
        layout.addWidget(self.cancel_button)
        layout.addStretch(1)

        self._timer = QTimer(self)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self.refresh_state)
        if start_timer:
            self._timer.start()
        self.refresh_state()

    @property
    def calibration_active(self) -> bool:
        state = self._states.get()
        return bool(state is not None and state.active)

    def _start(self) -> None:
        if self._motion_calibration_active():
            QMessageBox.warning(
                self,
                "Калибровка недоступна",
                "Сначала завершите калибровку движения камеры.",
            )
            return
        if not self._start_calibration(self.angle_input.value()):
            self.refresh_state()
            state = self._states.get()
            reason = (
                "Не выполнены условия запуска."
                if state is None
                else state.message
            )
            QMessageBox.warning(self, "Калибровка не запущена", reason)
            return
        self.refresh_state()

    def _cancel(self) -> None:
        if self.calibration_active:
            self._cancel_calibration("остановлено оператором")
        self.refresh_state()

    def abort(self, reason: str) -> None:
        if self.calibration_active:
            self._cancel_calibration(reason)
        self.refresh_state()

    def refresh_state(self) -> None:
        state = self._states.get()
        if state is None:
            self.status_label.setText("Состояние калибровки недоступно.")
            self.progress_label.setText("")
            self.start_button.setEnabled(False)
            self.cancel_button.setEnabled(False)
            self._refresh_profile()
            return
        self.status_label.setText(state.message)
        measurement = state.measurement
        if measurement is None or measurement.current_step is None:
            self.progress_label.setText("")
        else:
            step = measurement.current_step
            sign = "+" if step.direction > 0 else "−"
            self.progress_label.setText(
                f"Шаг {measurement.step_index + 1}/{measurement.step_count}: "
                f"{step.axis.upper()} {sign}; {step.kind.value}"
            )
        self.start_button.setEnabled(not state.active)
        self.cancel_button.setEnabled(state.active)
        self.angle_input.setEnabled(not state.active)
        self._refresh_profile()

    def _refresh_profile(self) -> None:
        profile = self._runtime.profile
        if profile is None:
            self.profile_label.setText(
                "Сохранённого профиля люфта для текущей механики нет."
            )
            return
        self.profile_label.setText(
            "Сохранённый профиль — дополнительная задержка после реверса:\n"
            f"X: +→− {profile.x.positive_to_negative_s:.3f} с; "
            f"−→+ {profile.x.negative_to_positive_s:.3f} с\n"
            f"Y: +→− {profile.y.positive_to_negative_s:.3f} с; "
            f"−→+ {profile.y.negative_to_positive_s:.3f} с"
        )

    def closeEvent(self, event: QCloseEvent) -> None:
        if self.calibration_active:
            self._cancel_calibration("окно калибровки закрыто оператором")
        event.accept()


__all__ = ["BacklashCalibrationWindow"]
