# Raspberry Pi runtime NavMin

Эта папка содержит файлы, которые запускаются непосредственно на Raspberry Pi системы NavMin, и инструкции по их установке. Код основного приложения ПК остаётся в `src/`.

## Аппаратная карта

| Raspberry Pi | Назначение | Поток/телеметрия | Дополнительно |
| --- | --- | --- | --- |
| `192.168.137.2` (`pi`) | Overview camera + GY-85 | camera → PC `192.168.137.1:8888`, GY-85 → PC `:8891` | камера без разворота |
| `192.168.137.4` (`pi1`) | Stereo Left | camera → PC `192.168.137.1:8889` | rotation 180°, buzzer UDP `:8893` |
| `192.168.137.3` (`pi2`) | Stereo Right | camera → PC `192.168.137.1:8890` | rotation 180°, buzzer UDP `:8893` |

Важно: физическая левая стереокамера — `.4`, физическая правая — `.3`. Это соответствие не менять местами при установке service-файлов.

## Где выполняется коррекция изображения

Геометрическая коррекция может выполняться на Raspberry Pi до JPEG/RTP либо на ПК после приёма. Режим выбирается в меню «Raspberry Pi» и должен совпадать с `frames-already-corrected` у соответствующей камеры в конфигурации ПК.

```text
camera RAW
→ rotation
→ distortion correction
→ stereo rectification (для Stereo Left/Right)
→ JPEG
→ RTP/JPEG
→ PC
```

При коррекции на Pi ПК не выполняет второй `remap`. При выключенной коррекции на Pi ПК применяет те же параметры калибровки к принятому кадру.

Для Overview применяется `K/D/new_camera_matrix`. Для Stereo Left применяется `K_left/D_left/R1/P1`, для Stereo Right — `K_right/D_right/R2/P2`. Матрица `Q` остаётся на ПК и используется для преобразования disparity в 3D/дистанцию; Raspberry sender её не использует.

## Камерный sender

Репозиторный файл:

```text
raspberry_pi/pi_camera_rtp_sender.py
```

Рабочий путь на каждой Raspberry Pi:

```text
/opt/navmin/pi_camera_rtp_sender.py
```

Текущие параметры всех трёх камер:

```text
1296×976
20 FPS
software JPEG
JPEG quality 90
RTP/JPEG payload type 26
```

Sender получает `SensorTimestamp` от Picamera2. Для software JPEG RTP PTS начинается с нуля при старте sender и равен разнице между текущим и первым sensor timestamp. Это сохраняет относительное время захвата кадров внутри текущего запуска сервиса.

На ПК текущий production `config/navmin.json` включает для всех трёх Raspberry RTP/JPEG источников:

```text
timestamp-mode = sensor-rtp-pts
```

При валидном PTS `FramePacket.source_timestamp` имеет источник `sensor-rtp-pts`. Если первый PTS отсутствует или некорректен, весь текущий сеанс источника использует `receive-time`. Если PTS нарушает монотонность уже после валидных кадров, ПК завершает текущее поколение камеры, переподключает источник и следующее поколение целиком запускает на `receive-time`. При следующем переподключении транспорт снова пробует настроенный `sensor-rtp-pts`. Внутри одного поколения два источника времени не смешиваются.

## Калибровки на Raspberry Pi

Authoritative файлы остаются в репозитории:

```text
config/calibration/overview_day.json
config/calibration/stereo.json
```

На Raspberry используются короткие рабочие имена:

```text
/opt/navmin/overview.json
/opt/navmin/stereo.json
```

Для текущего железа `overview_day.json` и `stereo.json` имеют размер калибровки `1296×976`. Sender намеренно завершает работу с ошибкой, если разрешение запуска не совпадает с разрешением calibration-файла.

## Systemd camera services

Репозиторные unit-файлы:

```text
raspberry_pi/systemd/navmin-overview-camera.service
raspberry_pi/systemd/navmin-stereo-left-camera.service
raspberry_pi/systemd/navmin-stereo-right-camera.service
```

Они устанавливаются в:

```text
/etc/systemd/system/
```

Соответствие:

| Raspberry Pi | Service | Camera role |
| --- | --- | --- |
| `.2` | `navmin-overview-camera.service` | Overview |
| `.4` | `navmin-stereo-left-camera.service` | `stereo-left` |
| `.3` | `navmin-stereo-right-camera.service` | `stereo-right` |

Новые unit-файлы заменяют исторические локальные имена `wide-camera.service` и ошибочно названный на `.4` `stereo-right-camera.service`. Старые службы нужно отключать только во время явного перехода на новые unit-файлы, чтобы одновременно не запускались два sender процесса на одной камере.

## Установка Overview на `.2`

Из корня репозитория на ПК:

```bash
scp raspberry_pi/pi_camera_rtp_sender.py pi@192.168.137.2:/tmp/
scp config/calibration/overview_day.json pi@192.168.137.2:/tmp/overview.json
scp raspberry_pi/systemd/navmin-overview-camera.service pi@192.168.137.2:/tmp/
```

На Raspberry `.2`:

```bash
sudo install -d -m 755 /opt/navmin
sudo install -m 755 /tmp/pi_camera_rtp_sender.py /opt/navmin/pi_camera_rtp_sender.py
sudo install -m 644 /tmp/overview.json /opt/navmin/overview.json
sudo install -m 644 /tmp/navmin-overview-camera.service /etc/systemd/system/navmin-overview-camera.service
sudo systemctl daemon-reload
sudo systemctl enable navmin-overview-camera.service
sudo systemctl restart navmin-overview-camera.service
sudo systemctl --no-pager --full status navmin-overview-camera.service
```

## Установка Stereo Left на `.4`

Из корня репозитория на ПК:

```bash
scp raspberry_pi/pi_camera_rtp_sender.py pi1@192.168.137.4:/tmp/
scp config/calibration/stereo.json pi1@192.168.137.4:/tmp/stereo.json
scp raspberry_pi/systemd/navmin-stereo-left-camera.service pi1@192.168.137.4:/tmp/
```

На Raspberry `.4`:

```bash
sudo install -d -m 755 /opt/navmin
sudo install -m 755 /tmp/pi_camera_rtp_sender.py /opt/navmin/pi_camera_rtp_sender.py
sudo install -m 644 /tmp/stereo.json /opt/navmin/stereo.json
sudo install -m 644 /tmp/navmin-stereo-left-camera.service /etc/systemd/system/navmin-stereo-left-camera.service
sudo systemctl daemon-reload
sudo systemctl enable navmin-stereo-left-camera.service
sudo systemctl restart navmin-stereo-left-camera.service
sudo systemctl --no-pager --full status navmin-stereo-left-camera.service
```

## Установка Stereo Right на `.3`

Из корня репозитория на ПК:

```bash
scp raspberry_pi/pi_camera_rtp_sender.py pi2@192.168.137.3:/tmp/
scp config/calibration/stereo.json pi2@192.168.137.3:/tmp/stereo.json
scp raspberry_pi/systemd/navmin-stereo-right-camera.service pi2@192.168.137.3:/tmp/
```

На Raspberry `.3`:

```bash
sudo install -d -m 755 /opt/navmin
sudo install -m 755 /tmp/pi_camera_rtp_sender.py /opt/navmin/pi_camera_rtp_sender.py
sudo install -m 644 /tmp/stereo.json /opt/navmin/stereo.json
sudo install -m 644 /tmp/navmin-stereo-right-camera.service /etc/systemd/system/navmin-stereo-right-camera.service
sudo systemctl daemon-reload
sudo systemctl enable navmin-stereo-right-camera.service
sudo systemctl restart navmin-stereo-right-camera.service
sudo systemctl --no-pager --full status navmin-stereo-right-camera.service
```

## Пищалка ручной фокусировки Stereo Left / Right

Репозиторный исполнитель:

```text
raspberry_pi/stereo_optical_focus.py
```

Рабочий путь на обеих стерео-Raspberry Pi:

```text
/opt/navmin/stereo_optical_focus.py
```

ПК считает резкость уже исправленного стереокадра и во время активной focus-сессии
отправляет **один ASCII UDP-пакет с частотой после каждого активного кадра**.
Маршрутизация фиксирована текущей аппаратной картой:

| Camera | Raspberry Pi | UDP | GPIO |
| --- | --- | --- | --- |
| Stereo Left | `192.168.137.4` (`pi1`) | `8893` | BCM18 / physical pin 12 |
| Stereo Right | `192.168.137.3` (`pi2`) | `8893` | BCM18 / physical pin 12 |

Допустимая команда — только десятичная частота `650..2200` Гц. Raspberry принимает
пакеты только от peer `192.168.137.1`. Команды `0`, `STOP` и другие строки не
используются и игнорируются. При выключении focus-сессии ПК просто перестаёт
посылать пакеты. Каждый принятый пакет запускает PWM примерно на `180 ms` с
`12%` duty cycle; пока предыдущий PWM pulse занят, следующий пакет игнорируется.
Поэтому после прекращения команд звук автоматически исчезает не позднее окончания
текущего короткого pulse.

Исполнитель требует Python-модуль `lgpio`. Перед включением service проверь:

```bash
python3 -c 'import lgpio; print(lgpio.__file__)'
```

### Установка focus buzzer на Stereo Left `.4`

На ПК:

```bash
scp raspberry_pi/stereo_optical_focus.py pi1@192.168.137.4:/tmp/
scp raspberry_pi/systemd/navmin-stereo-left-focus-buzzer.service pi1@192.168.137.4:/tmp/
```

На Raspberry `.4`:

```bash
sudo install -m 755 /tmp/stereo_optical_focus.py /opt/navmin/stereo_optical_focus.py
sudo install -m 644 /tmp/navmin-stereo-left-focus-buzzer.service /etc/systemd/system/navmin-stereo-left-focus-buzzer.service
sudo systemctl daemon-reload
sudo systemctl enable navmin-stereo-left-focus-buzzer.service
sudo systemctl restart navmin-stereo-left-focus-buzzer.service
sudo systemctl --no-pager --full status navmin-stereo-left-focus-buzzer.service
```

### Установка focus buzzer на Stereo Right `.3`

На ПК:

```bash
scp raspberry_pi/stereo_optical_focus.py pi2@192.168.137.3:/tmp/
scp raspberry_pi/systemd/navmin-stereo-right-focus-buzzer.service pi2@192.168.137.3:/tmp/
```

На Raspberry `.3`:

```bash
sudo install -m 755 /tmp/stereo_optical_focus.py /opt/navmin/stereo_optical_focus.py
sudo install -m 644 /tmp/navmin-stereo-right-focus-buzzer.service /etc/systemd/system/navmin-stereo-right-focus-buzzer.service
sudo systemctl daemon-reload
sudo systemctl enable navmin-stereo-right-focus-buzzer.service
sudo systemctl restart navmin-stereo-right-focus-buzzer.service
sudo systemctl --no-pager --full status navmin-stereo-right-focus-buzzer.service
```

Обе службы независимы от camera sender services: перезапуск пищалки не должен
перезапускать RTP/JPEG поток камеры.

## Проверка и диагностика камеры

На нужной Raspberry:

```bash
systemctl --no-pager --full status <service>
journalctl -u <service> -n 100 --no-pager
ps -ef | grep '[p]i_camera_rtp_sender.py'
```

Проверка установленных файлов:

```bash
sha256sum /opt/navmin/pi_camera_rtp_sender.py
python3 /opt/navmin/pi_camera_rtp_sender.py --help
```

При изменении sender или calibration-файла сначала скопировать новый файл, затем перезапустить только соответствующую службу и проверить `status`/`journalctl`.

## Buzzer focus feedback

На Stereo Left (`.4`) и Stereo Right (`.3`) buzzer принимает короткие числовые команды от ПК по UDP `8893` и управляет GPIO18. По тому же порту принимаются JSON-команды версии 1 для чтения и применения параметров камеры. Обработчик отвечает фактическим состоянием после перезапуска камеры; неподтверждённое изменение ПК не считает применённым.

Меню «Raspberry Pi» управляет FPS, стороной выполнения коррекции, JPEG-кодировщиком и качеством, шумоподавлением, ручной экспозицией и аналоговым усилением, балансом белого, усилением цветовых каналов, яркостью, контрастом, насыщенностью и резкостью. Разрешение и поворот отображаются без редактирования: их изменение требует новой калибровки. При ручной экспозиции задаются и выдержка, и аналоговое усиление. Каждое применение перезапускает только соответствующий камерный сервис; числовые команды пищалки продолжают работать.

Для установки на каждой стереокамере скопировать `pi_camera_rtp_sender.py`, `stereo_optical_focus.py` и соответствующий service-файл пищалки в `/tmp`, проверить `python3 -m py_compile`, затем установить в `/opt/navmin` и `/etc/systemd/system` и перезапустить две службы. Левой Pi нужен `--camera-role stereo-left`, правой — `--camera-role stereo-right` в службе пищалки. ПК принимает подтверждения по тому же UDP-порту `8893`.

## GY-85

GY-85 подключён к Overview Raspberry `.2` и отправляет raw accel/gyro/mag JSON на ПК `192.168.137.1:8891`. Текущий рабочий sender находится на `.2` в `/home/pi/send_gy85_udp.py` и запускается `navmin-gy85.service`.

Репозиторная версия GY-85 sender/service будет добавлена на этапе интеграции IMU. До этого существующую рабочую службу не изменять.
