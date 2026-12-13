"""Stereo Raspberry Pi camera settings over the acknowledged buzzer channel."""

from __future__ import annotations

from threading import Thread

from PyQt6.QtCore import QObject, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from navmin.contracts import CameraRole


class _ResultBridge(QObject):
    completed = pyqtSignal(object, object, object)


class PiCameraSettingsPage(QWidget):
    def __init__(self, controller, *, available_cameras: set[CameraRole], parent=None) -> None:
        super().__init__(parent)
        self._controller = controller
        self._bridge = _ResultBridge(self)
        self._bridge.completed.connect(self._completed)
        self._busy = False
        self._values: dict[CameraRole, dict] = {}

        layout = QVBoxLayout(self)
        header = QHBoxLayout()
        self.camera = QComboBox()
        for role, name in (
            (CameraRole.STEREO_LEFT, "Стерео левая"),
            (CameraRole.STEREO_RIGHT, "Стерео правая"),
        ):
            if role in available_cameras:
                self.camera.addItem(name, role)
        self.refresh_button = QPushButton("Прочитать с Pi")
        self.refresh_button.clicked.connect(self.refresh)
        header.addWidget(self.camera)
        header.addWidget(self.refresh_button)
        layout.addLayout(header)

        form = QFormLayout()
        self.rectification = QCheckBox("Исправлять на Pi; при выключении — на ПК")
        form.addRow("Дисторсия и выравнивание", self.rectification)
        self.fps = QSpinBox()
        self.fps.setRange(1, 60)
        form.addRow("Частота кадров, FPS", self.fps)
        self.jpeg_encoder = QComboBox()
        for value, label in (("auto", "Авто"), ("hardware", "Аппаратный"), ("software", "Программный")):
            self.jpeg_encoder.addItem(label, value)
        form.addRow("JPEG-кодировщик", self.jpeg_encoder)
        self.hardware_quality = QComboBox()
        for value, label in (("very-low", "Очень низкое"), ("low", "Низкое"), ("medium", "Среднее"), ("high", "Высокое"), ("very-high", "Очень высокое")):
            self.hardware_quality.addItem(label, value)
        form.addRow("Качество аппаратного JPEG", self.hardware_quality)
        self.jpeg_quality = QSpinBox()
        self.jpeg_quality.setRange(1, 100)
        form.addRow("Качество программного JPEG", self.jpeg_quality)
        self.noise_reduction = QComboBox()
        for value, label in ((None, "По умолчанию"), ("off", "Выкл."), ("fast", "Быстрое"), ("high-quality", "Высокое качество")):
            self.noise_reduction.addItem(label, value)
        form.addRow("Шумоподавление", self.noise_reduction)

        self.auto_exposure = QCheckBox("Авто")
        self.exposure_us = QSpinBox()
        self.exposure_us.setRange(30, 1_000_000)
        self.exposure_us.setSuffix(" мкс")
        exposure_row = QHBoxLayout()
        exposure_row.addWidget(self.auto_exposure)
        exposure_row.addWidget(self.exposure_us)
        form.addRow("Экспозиция", exposure_row)
        self.auto_gain = QCheckBox("Авто")
        self.auto_exposure.toggled.connect(self.auto_gain.setChecked)
        self.auto_gain.toggled.connect(self.auto_exposure.setChecked)
        self.analogue_gain = self._float_spin(1.0, 16.0, 0.1)
        gain_row = QHBoxLayout()
        gain_row.addWidget(self.auto_gain)
        gain_row.addWidget(self.analogue_gain)
        form.addRow("Аналоговое усиление", gain_row)
        self.awb_enabled = QCheckBox("Авто")
        form.addRow("Баланс белого", self.awb_enabled)
        self.auto_colour_gains = QCheckBox("Авто")
        self.red_gain = self._float_spin(0.0, 32.0, 0.1)
        self.blue_gain = self._float_spin(0.0, 32.0, 0.1)
        colour_row = QHBoxLayout()
        colour_row.addWidget(self.auto_colour_gains)
        colour_row.addWidget(QLabel("R"))
        colour_row.addWidget(self.red_gain)
        colour_row.addWidget(QLabel("B"))
        colour_row.addWidget(self.blue_gain)
        form.addRow("Усиление каналов", colour_row)

        self.optional = {}
        for key, title, low, high in (
            ("brightness", "Яркость", -1.0, 1.0),
            ("contrast", "Контраст", 0.0, 32.0),
            ("saturation", "Насыщенность", 0.0, 32.0),
            ("sharpness", "Резкость", 0.0, 16.0),
        ):
            default_box = QCheckBox("По умолчанию")
            value = self._float_spin(low, high, 0.1)
            row = QHBoxLayout()
            row.addWidget(default_box)
            row.addWidget(value)
            form.addRow(title, row)
            self.optional[key] = (default_box, value)
        self.fixed_geometry = QLabel("Разрешение и поворот: —")
        form.addRow("Калибровка", self.fixed_geometry)
        layout.addLayout(form)

        self.apply_button = QPushButton("Применить на Pi и ПК")
        self.apply_button.clicked.connect(self.apply)
        self.status = QLabel("Ожидание чтения настроек")
        self.status.setWordWrap(True)
        layout.addWidget(self.apply_button)
        layout.addWidget(self.status)
        layout.addStretch(1)
        self.camera.currentIndexChanged.connect(self._camera_changed)
        self._set_busy(False)

    @staticmethod
    def _float_spin(low: float, high: float, step: float) -> QDoubleSpinBox:
        widget = QDoubleSpinBox()
        widget.setRange(low, high)
        widget.setDecimals(2)
        widget.setSingleStep(step)
        return widget

    def _current_camera(self) -> CameraRole | None:
        value = self.camera.currentData()
        return value if isinstance(value, CameraRole) else None

    def _camera_changed(self, _index: int) -> None:
        role = self._current_camera()
        if role in self._values:
            self._show(self._values[role])
        elif role is not None:
            self.refresh()

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        self.refresh_button.setEnabled(not busy and self._controller is not None)
        self.apply_button.setEnabled(not busy and self._controller is not None and self._current_camera() in self._values)
        self.camera.setEnabled(not busy)

    def _run(self, op: str, role: CameraRole, patch: dict | None = None) -> None:
        self._set_busy(True)
        self.status.setText("Применение настроек…" if op == "set" else "Чтение настроек…")

        def worker() -> None:
            try:
                result = self._controller.set(role, patch) if op == "set" else self._controller.get(role)
                self._bridge.completed.emit(role, result, None)
            except Exception as exc:  # noqa: BLE001 - report background errors in the page
                self._bridge.completed.emit(role, None, str(exc))

        Thread(target=worker, daemon=True).start()

    def refresh(self) -> None:
        role = self._current_camera()
        if not self._busy and role is not None and self._controller is not None:
            self._run("get", role)

    def apply(self) -> None:
        role = self._current_camera()
        if self._busy or role is None or role not in self._values:
            return
        patch = {
            "rectification": self.rectification.isChecked(),
            "fps": self.fps.value(),
            "jpeg_encoder": self.jpeg_encoder.currentData(),
            "hardware_quality": self.hardware_quality.currentData(),
            "jpeg_quality": self.jpeg_quality.value(),
            "noise_reduction": self.noise_reduction.currentData(),
            "exposure_us": None if self.auto_exposure.isChecked() else self.exposure_us.value(),
            "analogue_gain": None if self.auto_gain.isChecked() else self.analogue_gain.value(),
            "awb_enabled": "on" if self.awb_enabled.isChecked() and self.auto_colour_gains.isChecked() else "off",
            "red_gain": None if self.auto_colour_gains.isChecked() else self.red_gain.value(),
            "blue_gain": None if self.auto_colour_gains.isChecked() else self.blue_gain.value(),
        }
        for key, (default_box, value) in self.optional.items():
            patch[key] = None if default_box.isChecked() else value.value()
        self._run("set", role, patch)

    def _completed(self, role: CameraRole, result: dict | None, error: str | None) -> None:
        self._set_busy(False)
        if error is not None:
            self.status.setText(f"Ошибка {role.value}: {error}")
            return
        assert result is not None
        self._values[role] = result
        if role is self._current_camera():
            self._show(result)
        self.status.setText(f"{role.value}: настройки подтверждены Pi и ПК")
        self._set_busy(False)

    def _show(self, values: dict) -> None:
        self.rectification.setChecked(bool(values["rectification"]))
        self.fps.setValue(int(values["fps"]))
        for combo, key in (
            (self.jpeg_encoder, "jpeg_encoder"),
            (self.hardware_quality, "hardware_quality"),
            (self.noise_reduction, "noise_reduction"),
        ):
            index = combo.findData(values[key])
            if index >= 0:
                combo.setCurrentIndex(index)
        self.jpeg_quality.setValue(int(values["jpeg_quality"]))
        exposure = values["exposure_us"]
        self.auto_exposure.setChecked(exposure is None)
        if exposure is not None:
            self.exposure_us.setValue(int(exposure))
        gain = values["analogue_gain"]
        self.auto_gain.setChecked(gain is None)
        if gain is not None:
            self.analogue_gain.setValue(float(gain))
        self.awb_enabled.setChecked(values["awb_enabled"] == "on")
        self.auto_colour_gains.setChecked(values["red_gain"] is None)
        if values["red_gain"] is not None:
            self.red_gain.setValue(float(values["red_gain"]))
            self.blue_gain.setValue(float(values["blue_gain"]))
        for key, (default_box, widget) in self.optional.items():
            value = values[key]
            default_box.setChecked(value is None)
            if value is not None:
                widget.setValue(float(value))
        self.fixed_geometry.setText(
            f"{values['width']} × {values['height']}, поворот {values['rotation']}°; "
            "изменение требует новой калибровки"
        )
