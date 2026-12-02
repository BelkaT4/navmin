# Руководство пользователя

NavMin управляет моторизованным поворотно-наклонным штативом камеры для
наблюдения и сопровождения летающих объектов на спортивных соревнованиях.
Внутреннее имя `Turret` в командах, конфигурации и API означает подсистему
управления приводами этого штатива; технические идентификаторы сохраняются без
переименования.

Основные operator-facing документы NavMin:

- [Быстрый старт](./quick-start.md) — обычный и diagnostic запуск, session artifacts и preflight.
- [Offline Hardware Runbook](./offline-hardware-runbook.md) — VIRTUAL, STM32, CAMERAS и REAL profiles, offline rehearsal, on-site configuration и hardware safety gates.
- [Калибровки](./calibration.md) — раздел пока в разработке; operational calibration boundaries для hardware day временно описаны в Offline Hardware Runbook.
- [Калибровка люфта редукторов](./backlash-calibration.md) — отдельная gyro-based процедура для механики турели.
- [Пищалка фокуса камеры](./focus-buzzer.md) — включение отдельной обратной связи резкости для каждой стереокамеры.
- [Устранение неисправностей](./troubleshooting.md) — раздел пока в разработке; текущие preflight/evidence procedures см. в Quick Start и Offline Hardware Runbook.
- [Дополнительные функции](./features.md) — раздел пока в разработке.
