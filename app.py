"""«Шорох» — приложение для ПК: шёпот текстом через звук, похожий на шум.

Запуск: значок «Шорох» в меню (после desktop/install.sh) или nix-shell --run 'python app.py'
"""

import asyncio
import ctypes.util
import os
import queue
import threading
import time

import numpy as np
import flet as ft

import shoroh


def _искать_portaudio_в_ld_library_path():
    """NixOS: без gcc/ld в PATH find_library не смотрит в LD_LIBRARY_PATH, и sounddevice не находит PortAudio.
    Подсказываем путь сами — до первого импорта sounddevice."""
    исходный = ctypes.util.find_library

    def найти(имя):
        путь = исходный(имя)
        if путь is None and имя == "portaudio":
            for папка in filter(None, os.environ.get("LD_LIBRARY_PATH", "").split(":")):
                if os.path.exists(кандидат := os.path.join(папка, "libportaudio.so.2")):
                    return кандидат
        return путь

    ctypes.util.find_library = найти


_искать_portaudio_в_ld_library_path()

ЧАСТОТА = shoroh.ЧАСТОТА
БУФЕР_С = 60
ПРОВЕРКА_С = 2.5
МАКС_БАЙТ = 280
РЕЖИМЫ = {"слышимый": (6000, "4–8 кГц"), "ультразвук": (20000, "18–22 кГц")}


def длительность(байт):
    чипов = 2 * shoroh.ПРЕАМБУЛА + shoroh.длина_данных(байт + shoroh.НОНС + shoroh.МЕТКА) + 2 * shoroh.ЗАПАС
    return чипов / shoroh.ПОЛОСА + 2 * shoroh.ПАУЗА


# --- звук -----------------------------------------------------------------------------


class Эфир:
    """Колонки и микрофон. Интерфейс только читает поля, поэтому потокам не нужен доступ к UI."""

    def __init__(self):
        self.уровень = 0.0
        self.входящие = queue.Queue()
        self.ошибки = queue.Queue()
        self.конец_передачи = 0.0
        self.начало_передачи = 0.0
        self._замок = threading.Lock()
        self._буфер = np.zeros(БУФЕР_С * ЧАСТОТА, np.float32)
        self._позиция = self._всего = 0
        self._вход = None
        self._стоп = threading.Event()

    @property
    def слушает(self):
        return self._вход is not None

    @property
    def передаёт(self):
        return time.time() < self.конец_передачи

    def отправить(self, текст, ключ, несущая):
        def работа():
            try:
                import sounddevice as sd

                звук = shoroh.передать(текст.encode(), ключ, несущая, ЧАСТОТА, номер=shoroh.слот())
                self.начало_передачи = time.time()
                self.конец_передачи = self.начало_передачи + звук.size / ЧАСТОТА
                sd.play(звук, ЧАСТОТА)
            except Exception as ошибка:  # noqa: BLE001 — показываем пользователю любую причину
                self.конец_передачи = 0
                self.ошибки.put(str(ошибка))

        threading.Thread(target=работа, daemon=True).start()

    def слушать(self, ключ, несущая):
        import sounddevice as sd

        self.настроить(ключ, несущая)
        self._стоп.clear()
        self._вход = sd.InputStream(samplerate=ЧАСТОТА, channels=1, dtype="float32", blocksize=2048, callback=lambda данные, *_: self.блок(данные[:, 0]))
        self._вход.start()
        threading.Thread(target=self._разбор, daemon=True).start()

    def настроить(self, ключ, несущая):
        self._ключ, self._несущая = ключ, несущая
        with self._замок:
            self._позиция = self._всего = 0

    def блок(self, x):
        """Кусок звука с микрофона: в кольцевой буфер и в индикатор громкости."""
        with self._замок:
            конец = self._позиция + x.size
            if конец <= self._буфер.size:
                self._буфер[self._позиция : конец] = x
            else:
                часть = self._буфер.size - self._позиция
                self._буфер[self._позиция :] = x[:часть]
                self._буфер[: x.size - часть] = x[часть:]
            self._позиция = конец % self._буфер.size
            self._всего += x.size
        дб = 20 * np.log10(np.sqrt(np.mean(x**2)) + 1e-9)
        self.уровень = float(np.clip((дб + 65) / 45, 0, 1))

    def замолчать(self):
        self._стоп.set()
        if self._вход is not None:
            self._вход.stop()
            self._вход.close()
            self._вход = None
        self.уровень = 0.0

    def _снимок(self):
        with self._замок:
            if self._всего < self._буфер.size:
                return self._буфер[: self._позиция].copy()
            return np.concatenate([self._буфер[self._позиция :], self._буфер[: self._позиция]])

    def _разбор(self):
        while not self._стоп.wait(ПРОВЕРКА_С):
            self.попытка()

    def попытка(self):
        """Ищет кадр в накопленном звуке; при успехе кладёт текст во входящие и очищает буфер."""
        запись = self._снимок()
        if запись.size < 3 * ЧАСТОТА:
            return False
        сейчас = shoroh.слот()
        try:
            сообщение = shoroh.принять(запись, self._ключ, self._несущая, ЧАСТОТА, номера=range(сейчас + 1, сейчас - 3, -1))
        except Exception as ошибка:  # noqa: BLE001
            self.ошибки.put(str(ошибка))
            return False
        if сообщение is None:
            return False
        self.входящие.put((time.strftime("%H:%M"), сообщение.decode(errors="replace")))
        with self._замок:
            self._позиция = self._всего = 0
        return True


# --- интерфейс ------------------------------------------------------------------------

МЯГКО = ft.AnimationCurve.EASE_IN_OUT_SINE
ВЫЕЗД = ft.AnimationCurve.EASE_OUT_CUBIC
ШИРИНА_ОКНА, ВЫСОТА_ОКНА = 800, 600  # 4:3
МИН_ШИРИНА, МИН_ВЫСОТА = 640, 480
ВЫСОТА_ПОЛОСЫ = 26

# палитра: белый, переходящий в нежно-голубой
ФОН_ВЕРХ, ФОН_НИЗ = "#FFFFFF", "#EDF4FF"
ГОЛУБОЙ = "#8DB7F5"
ГЛУБЖЕ = "#5A8FE3"
ДЫМКА = "#E6F0FE"
БУМАГА = "#FBFDFF"
КАЙМА = "#E1ECFB"
ТЕКСТ = "#2E3A4F"
ТИХИЙ = "#A3B3CC"
ОШИБКА = "#E3899A"


def прозрачность(доля, цвет):
    return ft.Colors.with_opacity(доля, цвет)


class Шар:
    """Центральный шар — он же главная кнопка: дышит в покое, следует за громкостью при приёме, пускает круги при передаче."""

    РАЗМЕР = 240
    ЯДРО = 120
    ЗНАЧКИ = {
        "отправка": ft.Icons.SEND_ROUNDED,
        "приём": ft.Icons.MIC_NONE_ROUNDED,
        "эфир": ft.Icons.GRAPHIC_EQ_ROUNDED,
        "слух": ft.Icons.HEARING_ROUNDED,
    }

    def __init__(self, по_нажатию):
        self.круги = [self._новый_круг(0) for _ in range(4)]
        self.ореол = ft.Container(
            width=200, height=200, shape=ft.BoxShape.CIRCLE,
            gradient=ft.RadialGradient(colors=[прозрачность(0.45, ГОЛУБОЙ), прозрачность(0, ГОЛУБОЙ)]),
            scale=0.95, animate_scale=ft.Animation(2400, МЯГКО),
        )
        # все значки живут постоянно и меняются прозрачностью/масштабом: без перемонтирования нечему «перезапускаться»
        self.значки = {
            ключ: ft.Container(
                ft.Icon(имя, color=ГЛУБЖЕ, size=36), alignment=ft.Alignment.CENTER,
                opacity=0, scale=0.5, animate_opacity=ft.Animation(260, ft.AnimationCurve.EASE_OUT),
                animate_scale=ft.Animation(420, ft.AnimationCurve.EASE_OUT_BACK),
            )
            for ключ, имя in self.ЗНАЧКИ.items()
        }
        self.ядро = ft.Container(
            width=self.ЯДРО, height=self.ЯДРО, shape=ft.BoxShape.CIRCLE, alignment=ft.Alignment.CENTER,
            gradient=ft.LinearGradient(begin=ft.Alignment.TOP_LEFT, end=ft.Alignment.BOTTOM_RIGHT, colors=["#C9DFFF", "#F2F7FF"]),
            border=ft.Border.all(1, "#FFFFFF"),
            shadow=ft.BoxShadow(blur_radius=40, spread_radius=1, color=прозрачность(0.4, ГОЛУБОЙ), offset=ft.Offset(0, 10)),
            content=ft.Stack(list(self.значки.values()), alignment=ft.Alignment.CENTER),
            scale=1, animate_scale=ft.Animation(160, ft.AnimationCurve.EASE_OUT), on_click=по_нажатию,
        )
        self.гнёзда = [ft.Container(к, alignment=ft.Alignment.CENTER, width=self.РАЗМЕР, height=self.РАЗМЕР) for к in self.круги]
        self.вид = ft.Container(
            width=self.РАЗМЕР, height=self.РАЗМЕР,
            content=ft.Stack([*self.гнёзда, *(ft.Container(к, alignment=ft.Alignment.CENTER, width=self.РАЗМЕР, height=self.РАЗМЕР) for к in (self.ореол, self.ядро))]),
        )
        self._вдох = False
        self._следующий_круг = 0
        self._значок = None
        self.значок_("отправка")

    _номер_круга = 0

    @classmethod
    def _новый_круг(cls, прозрачность_=0.9):
        # уникальный key: иначе Flutter переиспользует состояние прошлого круга и анимирует от его конца
        cls._номер_круга += 1
        return ft.Container(
            key=f"круг-{cls._номер_круга}", width=cls.ЯДРО, height=cls.ЯДРО, shape=ft.BoxShape.CIRCLE,
            border=ft.Border.all(1.5, прозрачность(0.8, ГОЛУБОЙ)),
            scale=1, opacity=прозрачность_, animate_scale=ft.Animation(1900, ft.AnimationCurve.EASE_OUT_CUBIC),
            animate_opacity=ft.Animation(1900, ft.AnimationCurve.EASE_IN),
        )

    def значок_(self, ключ):
        if self._значок == ключ:
            return
        self._значок = ключ
        for имя, значок in self.значки.items():
            значок.opacity, значок.scale = (1, 1) if имя == ключ else (0, 0.5)

    def дышать(self):
        self._вдох = not self._вдох
        self.ореол.scale = 1.12 if self._вдох else 0.9

    def круг(self):
        """Кладёт в очередное гнездо новый круг у края шара; разлетается он вторым шагом — разлететься()."""
        i = self._следующий_круг
        self._следующий_круг = (i + 1) % len(self.круги)
        self.круги[i] = self.гнёзда[i].content = self._новый_круг()
        return self.гнёзда[i]

    def разлететься(self, гнездо):
        гнездо.content.scale, гнездо.content.opacity = 2.0, 0


class КнопкаОкна:
    """Кнопка окна в стиле шара: бледный кружок, при наведении растёт, наливается цветом и показывает значок."""

    РАЗМЕР = 15

    def __init__(self, значок, действие, подсказка, опасная=False):
        self._цвет = ОШИБКА if опасная else ГОЛУБОЙ
        self._иконка = ft.Icon(значок, size=10, color="#FFFFFF")
        self._значок = ft.Container(self._иконка, opacity=0, animate_opacity=ft.Animation(150, ft.AnimationCurve.EASE_OUT), alignment=ft.Alignment.CENTER)
        self.вид = ft.Container(
            width=self.РАЗМЕР, height=self.РАЗМЕР, shape=ft.BoxShape.CIRCLE, alignment=ft.Alignment.CENTER,
            bgcolor=ДЫМКА, border=ft.Border.all(1, КАЙМА), content=self._значок, tooltip=подсказка,
            scale=1, animate=ft.Animation(200, ft.AnimationCurve.EASE_OUT),
            animate_scale=ft.Animation(260, ft.AnimationCurve.EASE_OUT_BACK),
            on_click=действие, on_hover=self._наведение,
        )

    def значок(self, имя):
        self._иконка.icon = имя

    def _наведение(self, событие):
        внутри = событие.data in (True, "true")
        self.вид.bgcolor = self._цвет if внутри else ДЫМКА
        self.вид.border = ft.Border.all(1, self._цвет if внутри else КАЙМА)
        self.вид.scale = 1.3 if внутри else 1
        self._значок.opacity = 1 if внутри else 0
        self.вид.update()


def ручки_масштаба(page):
    """Невидимые полоски по краям и уголки: без системной рамки окно тянется за них (пропорцию 4:3 держит aspect_ratio)."""
    к, у = 6, 16  # толщина края, размер угла
    E, C = ft.WindowResizeEdge, ft.MouseCursor
    места = [
        (E.TOP, C.RESIZE_UP_DOWN, dict(top=0, left=у, right=у, height=к)),
        (E.BOTTOM, C.RESIZE_UP_DOWN, dict(bottom=0, left=у, right=у, height=к)),
        (E.LEFT, C.RESIZE_LEFT_RIGHT, dict(left=0, top=у, bottom=у, width=к)),
        (E.RIGHT, C.RESIZE_LEFT_RIGHT, dict(right=0, top=у, bottom=у, width=к)),
        (E.TOP_LEFT, C.RESIZE_UP_LEFT_DOWN_RIGHT, dict(top=0, left=0, width=у, height=у)),
        (E.BOTTOM_RIGHT, C.RESIZE_UP_LEFT_DOWN_RIGHT, dict(bottom=0, right=0, width=у, height=у)),
        (E.TOP_RIGHT, C.RESIZE_UP_RIGHT_DOWN_LEFT, dict(top=0, right=0, width=у, height=у)),
        (E.BOTTOM_LEFT, C.RESIZE_UP_RIGHT_DOWN_LEFT, dict(bottom=0, left=0, width=у, height=у)),
    ]
    return [
        ft.GestureDetector(
            content=ft.Container(bgcolor=ft.Colors.TRANSPARENT), mouse_cursor=курсор,
            on_pan_start=lambda _, край=край: page.run_task(page.window.start_resizing, край), **где,
        )
        for край, курсор, где in места
    ]


def карточка(время, текст):
    return ft.Container(
        content=ft.Row(
            [
                ft.Text(текст, size=15, selectable=True, color=ТЕКСТ, expand=True),
                ft.Text(время, size=11, color=ТИХИЙ),
            ],
            vertical_alignment=ft.CrossAxisAlignment.START,
        ),
        padding=ft.Padding.symmetric(horizontal=16, vertical=12),
        border_radius=16, bgcolor=БУМАГА, border=ft.Border.all(1, КАЙМА),
        opacity=0, offset=ft.Offset(0, 0.4),
        animate_opacity=ft.Animation(500, ВЫЕЗД), animate_offset=ft.Animation(550, ВЫЕЗД),
    )


def main(page: ft.Page):
    page.title = "Шорох"
    # без системного заголовка, пропорция 4:3 при любом масштабе
    page.window.title_bar_hidden = True
    page.window.title_bar_buttons_hidden = True
    page.window.width, page.window.height = ШИРИНА_ОКНА, ВЫСОТА_ОКНА
    page.window.min_width, page.window.min_height = МИН_ШИРИНА, МИН_ВЫСОТА
    page.window.aspect_ratio = ШИРИНА_ОКНА / ВЫСОТА_ОКНА
    page.theme_mode = ft.ThemeMode.LIGHT
    page.theme = ft.Theme(color_scheme_seed=ГОЛУБОЙ)
    page.bgcolor = ФОН_ВЕРХ
    page.padding = 0
    page.spacing = 0

    эфир = Эфир()
    состояние = {"режим": "отправка", "несущая": "слышимый"}

    # --- статус: одно короткое слово под шаром, только когда есть что сказать
    статус = ft.AnimatedSwitcher(ft.Text("", key=""), duration=300, reverse_duration=150, transition=ft.AnimatedSwitcherTransition.FADE)

    def сказать(текст="", важно=False):
        if статус.content.key == текст:
            return
        статус.content = ft.Text(текст, key=текст, size=12, text_align=ft.TextAlign.CENTER, color=ОШИБКА if важно else ТИХИЙ)

    # --- ключ и полоса
    ключ = ft.TextField(
        hint_text="ключ", password=True, can_reveal_password=True, dense=True,
        prefix_icon=ft.Icons.KEY_ROUNDED, border_radius=14, filled=True, fill_color=БУМАГА,
        border_color=КАЙМА, focused_border_color=ГОЛУБОЙ, text_size=14, color=ТЕКСТ,
        hint_style=ft.TextStyle(color=ТИХИЙ), cursor_color=ГЛУБЖЕ,
        expand=True, offset=ft.Offset(0, 0), animate_offset=ft.Animation(70, ft.AnimationCurve.EASE_IN_OUT),
    )
    подпись_полосы = ft.Text("", size=12, color=ГЛУБЖЕ)
    чип_полосы = ft.Container(
        content=ft.Row([ft.Icon(ft.Icons.GRAPHIC_EQ_ROUNDED, size=15, color=ГОЛУБОЙ), подпись_полосы], spacing=6, tight=True),
        padding=ft.Padding.symmetric(horizontal=12, vertical=10), border_radius=14,
        bgcolor=ДЫМКА, ink=True, tooltip="полоса: слышимый звук или ультразвук",
    )

    def обновить_полосу():
        подпись_полосы.value = РЕЖИМЫ[состояние["несущая"]][1]

    def сменить_полосу(_=None):
        состояние["несущая"] = "ультразвук" if состояние["несущая"] == "слышимый" else "слышимый"
        обновить_полосу()
        if эфир.слушает:
            эфир.замолчать()
            начать_слушать()
        page.update()

    чип_полосы.on_click = сменить_полосу
    обновить_полосу()

    async def встряхнуть_ключ():
        for сдвиг in (0.04, -0.04, 0.025, -0.025, 0):
            ключ.offset = ft.Offset(сдвиг, 0)
            ключ.update()
            await asyncio.sleep(0.07)

    def ключ_есть():
        if ключ.value:
            return True
        page.run_task(встряхнуть_ключ)
        return False

    # --- отправка
    поле = ft.TextField(
        hint_text="что прошептать", multiline=True, min_lines=7, max_lines=7, text_size=16, color=ТЕКСТ,
        border=ft.InputBorder.NONE, hint_style=ft.TextStyle(color=ТИХИЙ), cursor_color=ГЛУБЖЕ, content_padding=0,
    )
    счётчик = ft.Text("", size=11, color=ТИХИЙ)
    прогресс = ft.ProgressBar(value=0, bar_height=3, color=ГОЛУБОЙ, bgcolor=ДЫМКА, border_radius=2, opacity=0, animate_opacity=300, expand=True)

    def пересчитать(_=None):
        байт = len((поле.value or "").encode())
        счётчик.value = "" if not байт else (f"{байт - МАКС_БАЙТ} байт лишних" if байт > МАКС_БАЙТ else f"≈ {длительность(байт):.0f} с")
        счётчик.color = ОШИБКА if байт > МАКС_БАЙТ else ТИХИЙ
        page.update()

    поле.on_change = пересчитать

    def отправить(_=None):
        текст = (поле.value or "").strip()
        if эфир.передаёт or not текст or len(текст.encode()) > МАКС_БАЙТ or not ключ_есть():
            return
        эфир.отправить(текст, ключ.value, РЕЖИМЫ[состояние["несущая"]][0])

    панель_отправки = ft.Container(
        key="отправка", expand=True,
        content=ft.Column(
            [
                ft.Container(content=поле, padding=ft.Padding.symmetric(horizontal=18, vertical=16), border_radius=20, bgcolor=БУМАГА, border=ft.Border.all(1, КАЙМА), expand=True),
                ft.Row([прогресс, счётчик], spacing=12, height=16, vertical_alignment=ft.CrossAxisAlignment.CENTER),
            ],
            spacing=10, horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
        ),
    )

    # --- приём
    лента = ft.ListView(spacing=10, expand=True)
    панель_приёма = ft.Container(key="приём", content=лента, expand=True)

    def начать_слушать():
        try:
            эфир.слушать(ключ.value, РЕЖИМЫ[состояние["несущая"]][0])
        except Exception as ошибка:  # noqa: BLE001
            сказать(f"нет микрофона: {ошибка}", важно=True)

    def переключить_слух():
        if эфир.слушает:
            эфир.замолчать()
        elif ключ_есть():
            начать_слушать()
        page.update()

    # --- шар и переключатель режимов
    шар = Шар(lambda _: отправить() if состояние["режим"] == "отправка" else переключить_слух())
    панели = ft.AnimatedSwitcher(
        панель_отправки, duration=380, reverse_duration=200, transition=ft.AnimatedSwitcherTransition.FADE,
        switch_in_curve=ВЫЕЗД, expand=True,
    )

    ШИРИНА = 260
    бегунок = ft.Container(
        width=ШИРИНА / 2 - 4, height=34, left=4, top=4, border_radius=17, bgcolor="#FFFFFF",
        # без тени (в зазоре 4 px она читалась как ореол за краем подложки) и кривая без «перелёта»
        border=ft.Border.all(1, КАЙМА),
        animate_position=ft.Animation(340, ft.AnimationCurve.EASE_IN_OUT_CUBIC),
    )
    подписи = {}

    def вкладка(режим, текст):
        # приглушаем цветом, а не opacity: полупрозрачный текст рисуется в слое по рамке строки,
        # и верх заглавной буквы срезается ровной полоской
        подписи[режим] = ft.Text(текст, size=13, weight=ft.FontWeight.W_500, color=ТЕКСТ if режим == "отправка" else ТИХИЙ)
        return ft.Container(content=подписи[режим], alignment=ft.Alignment.CENTER, width=ШИРИНА / 2, height=42, on_click=lambda _: выбрать(режим))

    def выбрать(режим):
        if состояние["режим"] == режим:
            return
        состояние["режим"] = режим
        бегунок.left = 4 if режим == "отправка" else ШИРИНА / 2
        for имя, подпись in подписи.items():
            подпись.color = ТЕКСТ if имя == режим else ТИХИЙ
        панели.content = панель_отправки if режим == "отправка" else панель_приёма
        if режим == "отправка" and эфир.слушает:
            эфир.замолчать()
        сказать()
        page.update()

    переключатель = ft.Container(
        width=ШИРИНА, height=42, border_radius=21, bgcolor=ДЫМКА, clip_behavior=ft.ClipBehavior.ANTI_ALIAS,
        content=ft.Stack([бегунок, ft.Row([вкладка("отправка", "Отправить"), вкладка("приём", "Слушать")], spacing=0)]),
    )

    # --- своя полоса окна: название, место, за которое таскать, и кнопки
    def закрыть(_=None):
        эфир.замолчать()
        page.run_task(page.window.close)

    def свернуть(_=None):
        # сначала сброс: после восстановления окна флаг мог остаться True, и повторное «свернуть» не сработало бы
        page.window.minimized = False
        page.update()
        page.window.minimized = True
        page.update()

    def во_весь_экран(_=None):
        page.window.full_screen = not page.window.full_screen
        кнопка_экрана.значок(ft.Icons.CLOSE_FULLSCREEN_ROUNDED if page.window.full_screen else ft.Icons.OPEN_IN_FULL_ROUNDED)
        page.update()

    кнопка_экрана = КнопкаОкна(ft.Icons.OPEN_IN_FULL_ROUNDED, во_весь_экран, "во весь экран")
    полоса_окна = ft.Row(
        [
            ft.WindowDragArea(
                ft.Container(
                    ft.Text("шорох", size=13, weight=ft.FontWeight.W_300, color=ГОЛУБОЙ, style=ft.TextStyle(letter_spacing=8)),
                    alignment=ft.Alignment.CENTER_LEFT, height=ВЫСОТА_ПОЛОСЫ,
                ),
                maximizable=False, expand=True,
            ),
            ft.Row(
                [КнопкаОкна(ft.Icons.REMOVE_ROUNDED, свернуть, "свернуть").вид, кнопка_экрана.вид, КнопкаОкна(ft.Icons.CLOSE_ROUNDED, закрыть, "закрыть", опасная=True).вид],
                spacing=9,
            ),
        ],
        height=ВЫСОТА_ПОЛОСЫ,
    )

    левая = ft.Column(
        [ft.Container(expand=True), шар.вид, ft.Container(статус, height=18, alignment=ft.Alignment.CENTER), ft.Container(expand=True)],
        expand=True, horizontal_alignment=ft.CrossAxisAlignment.CENTER, spacing=8,
    )
    правая = ft.Column(
        [ft.Row([переключатель], alignment=ft.MainAxisAlignment.CENTER), панели, ft.Row([ключ, чип_полосы], spacing=8)],
        expand=True, spacing=16,
    )
    page.add(
        ft.Stack(
            [
                ft.Container(
                    expand=True,
                    gradient=ft.LinearGradient(begin=ft.Alignment.TOP_LEFT, end=ft.Alignment.BOTTOM_RIGHT, colors=[ФОН_ВЕРХ, ФОН_НИЗ]),
                    padding=ft.Padding.only(left=28, right=18, top=12, bottom=28),
                    content=ft.Column(
                        [
                            полоса_окна,
                            ft.Container(
                                ft.Row([левая, правая], spacing=24, expand=True, vertical_alignment=ft.CrossAxisAlignment.STRETCH),
                                padding=ft.Padding.only(right=10), expand=True,
                            ),
                        ],
                        spacing=8, expand=True,
                    ),
                ),
                *ручки_масштаба(page),
            ],
            expand=True,
        )
    )

    # --- общий цикл анимации: читает состояние звука и двигает интерфейс
    async def цикл():
        следующий_вдох = следующий_круг = 0.0
        была_передача = False
        while True:
            сейчас = time.time()
            передаёт, слушает = эфир.передаёт, эфир.слушает

            if передаёт:
                шар.значок_("эфир")
                if сейчас >= следующий_круг:
                    круг = шар.круг()
                    круг.update()
                    await asyncio.sleep(0.03)
                    шар.разлететься(круг)
                    следующий_круг = сейчас + 0.55
                доля = (сейчас - эфир.начало_передачи) / max(1e-3, эфир.конец_передачи - эфир.начало_передачи)
                прогресс.opacity, прогресс.value = 1, max(0.0, min(1.0, доля))
                шар.ядро.scale = 1.04 + 0.03 * np.sin(сейчас * 9)
                сказать(f"{эфир.конец_передачи - сейчас:.0f} с")
            elif слушает:
                шар.значок_("слух")
                шар.ядро.scale = 0.96 + 0.3 * эфир.уровень
                сказать("слушаю")
                if эфир.уровень > 0.55 and сейчас >= следующий_круг:
                    круг = шар.круг()
                    круг.update()
                    await asyncio.sleep(0.03)
                    шар.разлететься(круг)
                    следующий_круг = сейчас + 0.8
            else:
                шар.значок_(состояние["режим"])
                шар.ядро.scale = 1
                if not статус.content.color == ОШИБКА:
                    сказать()

            if была_передача and not передаёт:
                прогресс.opacity, прогресс.value = 0, 0
            была_передача = передаёт

            if not передаёт and сейчас >= следующий_вдох:
                шар.дышать()
                следующий_вдох = сейчас + 2.4

            while not эфир.ошибки.empty():
                сказать(эфир.ошибки.get(), важно=True)

            новые = []
            while not эфир.входящие.empty():
                к = карточка(*эфир.входящие.get())
                лента.controls.insert(0, к)
                новые.append(к)
            if новые:
                волна = [шар.круг() for _ in range(3)]
                page.update()
                await asyncio.sleep(0.05)
                for к in новые:
                    к.opacity, к.offset = 1, ft.Offset(0, 0)
                for гнездо in волна:
                    шар.разлететься(гнездо)

            page.update()
            await asyncio.sleep(0.08)

    page.data = {"эфир": эфир, "выбрать": выбрать, "поле": поле, "ключ": ключ, "пересчитать": пересчитать, "кнопка_экрана": кнопка_экрана}
    async def выровнять_размер():
        # заголовок прячется уже после первой установки размера, и его ~47 px достаются содержимому;
        # повторяем размер, когда окно готово (тем же значением flet ничего бы не отправил — отсюда +1)
        await asyncio.sleep(0.3)
        page.window.width, page.window.height = ШИРИНА_ОКНА + 1, ВЫСОТА_ОКНА + 1
        page.update()
        await asyncio.sleep(0.05)
        page.window.width, page.window.height = ШИРИНА_ОКНА, ВЫСОТА_ОКНА
        page.update()

    page.on_close = lambda _: эфир.замолчать()
    page.run_task(выровнять_размер)
    page.run_task(цикл)


if __name__ == "__main__":
    ft.run(main)
