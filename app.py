"""«Шорох» — приложение для ПК: шёпот текстом через звук, похожий на шум.

Запуск: nix-shell --run 'python app.py'
"""

import asyncio
import queue
import threading
import time

import numpy as np
import flet as ft

import shoroh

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


def прозрачность(доля, цвет):
    return ft.Colors.with_opacity(доля, цвет)


class Шар:
    """Центральный шар: дышит в покое, следует за громкостью при приёме, пускает круги при передаче."""

    РАЗМЕР = 280
    ЗНАЧКИ = {
        "отправка": ft.Icons.SEND_ROUNDED,
        "приём": ft.Icons.MIC_NONE_ROUNDED,
        "эфир": ft.Icons.GRAPHIC_EQ_ROUNDED,
        "слух": ft.Icons.HEARING_ROUNDED,
    }

    def __init__(self, по_нажатию):
        self.круги = [self._новый_круг(0) for _ in range(4)]
        self.ореол = ft.Container(
            width=230, height=230, shape=ft.BoxShape.CIRCLE,
            gradient=ft.RadialGradient(colors=[прозрачность(0.28, ft.Colors.PRIMARY), прозрачность(0, ft.Colors.PRIMARY)]),
            scale=0.95, animate_scale=ft.Animation(2400, МЯГКО),
        )
        # все значки живут постоянно и меняются прозрачностью/масштабом: без перемонтирования нечему «перезапускаться»
        self.значки = {
            ключ: ft.Container(
                ft.Icon(имя, color=ft.Colors.ON_PRIMARY, size=40), alignment=ft.Alignment.CENTER,
                opacity=0, scale=0.5, animate_opacity=ft.Animation(260, ft.AnimationCurve.EASE_OUT),
                animate_scale=ft.Animation(420, ft.AnimationCurve.EASE_OUT_BACK),
            )
            for ключ, имя in self.ЗНАЧКИ.items()
        }
        self.значок = ft.Stack(list(self.значки.values()), alignment=ft.Alignment.CENTER)
        self.ядро = ft.Container(
            width=136, height=136, shape=ft.BoxShape.CIRCLE, alignment=ft.Alignment.CENTER,
            gradient=ft.LinearGradient(begin=ft.Alignment.TOP_LEFT, end=ft.Alignment.BOTTOM_RIGHT, colors=[ft.Colors.PRIMARY, ft.Colors.TERTIARY]),
            shadow=ft.BoxShadow(blur_radius=50, spread_radius=2, color=прозрачность(0.35, ft.Colors.PRIMARY), offset=ft.Offset(0, 12)),
            content=self.значок, scale=1, animate_scale=ft.Animation(160, ft.AnimationCurve.EASE_OUT),
            on_click=по_нажатию, tooltip=None,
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
    def _новый_круг(cls, прозрачность_=0.8):
        # уникальный key: иначе Flutter переиспользует состояние прошлого круга и анимирует от его конца
        cls._номер_круга += 1
        return ft.Container(
            key=f"круг-{cls._номер_круга}", width=140, height=140, shape=ft.BoxShape.CIRCLE,
            border=ft.Border.all(2, прозрачность(0.6, ft.Colors.PRIMARY)),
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
        self.ореол.scale = 1.1 if self._вдох else 0.92

    def круг(self):
        """Кладёт в очередное гнездо новый круг у края шара; разлетается он вторым шагом — разлететься()."""
        i = self._следующий_круг
        self._следующий_круг = (i + 1) % len(self.круги)
        self.круги[i] = self.гнёзда[i].content = self._новый_круг()
        return self.гнёзда[i]

    def разлететься(self, гнездо):
        гнездо.content.scale, гнездо.content.opacity = 2.1, 0


def карточка(время, текст):
    return ft.Container(
        content=ft.Column(
            [
                ft.Text(текст, size=16, selectable=True, color=ft.Colors.ON_SURFACE),
                ft.Text(f"поймано в {время}", size=11, color=ft.Colors.ON_SURFACE_VARIANT),
            ],
            spacing=6,
        ),
        padding=ft.Padding.symmetric(horizontal=18, vertical=14),
        border_radius=20,
        bgcolor=ft.Colors.SURFACE_CONTAINER_LOW,
        border=ft.Border.all(1, прозрачность(0.5, ft.Colors.OUTLINE_VARIANT)),
        opacity=0, offset=ft.Offset(0, 0.4),
        animate_opacity=ft.Animation(500, ВЫЕЗД), animate_offset=ft.Animation(550, ВЫЕЗД),
    )


def main(page: ft.Page):
    page.title = "Шорох"
    page.window.width, page.window.height = 460, 820
    page.window.min_width, page.window.min_height = 400, 700
    page.theme_mode = ft.ThemeMode.SYSTEM
    page.theme = ft.Theme(color_scheme_seed="#6F86FF")
    page.dark_theme = ft.Theme(color_scheme_seed="#93A6FF")
    page.padding = 0
    page.spacing = 0

    эфир = Эфир()
    состояние = {"режим": "отправка", "несущая": "слышимый", "было_передачи": False}

    # --- верх: название и статус
    статус = ft.AnimatedSwitcher(
        ft.Text("", key="пусто"), duration=300, reverse_duration=150, transition=ft.AnimatedSwitcherTransition.FADE,
    )

    def сказать(текст, важно=False):
        if статус.content.key == текст:
            return
        статус.content = ft.Text(
            текст, key=текст, size=13, text_align=ft.TextAlign.CENTER,
            color=ft.Colors.ERROR if важно else ft.Colors.ON_SURFACE_VARIANT,
        )

    заголовок = ft.Column(
        [
            ft.Text("шорох", size=34, weight=ft.FontWeight.W_200, style=ft.TextStyle(letter_spacing=10), color=ft.Colors.ON_SURFACE),
            ft.Text("текст, который звучит как тишина", size=13, color=ft.Colors.ON_SURFACE_VARIANT),
        ],
        horizontal_alignment=ft.CrossAxisAlignment.CENTER, spacing=2,
    )

    # --- ключ и полоса
    ключ = ft.TextField(
        hint_text="общий ключ", password=True, can_reveal_password=True, dense=True,
        prefix_icon=ft.Icons.KEY_ROUNDED, border_radius=16, filled=True,
        fill_color=ft.Colors.SURFACE_CONTAINER_LOW, border_color=прозрачность(0.5, ft.Colors.OUTLINE_VARIANT),
        focused_border_color=прозрачность(0.6, ft.Colors.PRIMARY), text_size=14,
        expand=True, offset=ft.Offset(0, 0), animate_offset=ft.Animation(70, ft.AnimationCurve.EASE_IN_OUT),
    )
    подпись_полосы = ft.Text("", size=12, color=ft.Colors.ON_SURFACE_VARIANT)
    чип_полосы = ft.Container(
        content=ft.Row([ft.Icon(ft.Icons.GRAPHIC_EQ_ROUNDED, size=16, color=ft.Colors.PRIMARY), подпись_полосы], spacing=6, tight=True),
        padding=ft.Padding.symmetric(horizontal=14, vertical=10), border_radius=16,
        bgcolor=ft.Colors.SURFACE_CONTAINER_LOW, animate=ft.Animation(250, ВЫЕЗД), ink=True,
    )

    def обновить_полосу():
        имя = состояние["несущая"]
        подпись_полосы.value = f"{имя} · {РЕЖИМЫ[имя][1]}"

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
        for сдвиг in (0.03, -0.03, 0.02, -0.02, 0):
            ключ.offset = ft.Offset(сдвиг, 0)
            ключ.update()
            await asyncio.sleep(0.07)

    def ключ_есть():
        if ключ.value:
            return True
        сказать("сначала задайте общий ключ", важно=True)
        page.run_task(встряхнуть_ключ)
        return False

    # --- отправка
    поле = ft.TextField(
        hint_text="Что прошептать?", multiline=True, min_lines=3, max_lines=6, text_size=18,
        border=ft.InputBorder.NONE, hint_style=ft.TextStyle(color=прозрачность(0.5, ft.Colors.ON_SURFACE_VARIANT)),
        content_padding=0,
    )
    счётчик = ft.Text("", size=12, color=ft.Colors.ON_SURFACE_VARIANT)
    полоска = ft.Container(height=3, width=0, border_radius=2, bgcolor=ft.Colors.PRIMARY)
    дорожка = ft.Container(content=полоска, height=3, border_radius=2, bgcolor=прозрачность(0.12, ft.Colors.PRIMARY), opacity=0, animate_opacity=300)

    def пересчитать(_=None):
        байт = len((поле.value or "").encode())
        счётчик.value = f"{байт} / {МАКС_БАЙТ} байт · ≈ {длительность(байт):.0f} с звука" if байт else ""
        счётчик.color = ft.Colors.ERROR if байт > МАКС_БАЙТ else ft.Colors.ON_SURFACE_VARIANT
        page.update()

    поле.on_change = пересчитать

    def отправить(_=None):
        текст = (поле.value or "").strip()
        if эфир.передаёт:
            return
        if not текст:
            сказать("напишите что-нибудь")
            page.update()
            return
        if len(текст.encode()) > МАКС_БАЙТ or not ключ_есть():
            page.update()
            return
        эфир.отправить(текст, ключ.value, РЕЖИМЫ[состояние["несущая"]][0])
        сказать("шепчу…")
        page.update()

    кнопка = ft.FilledButton(
        content=ft.Text("Прошептать", size=15), icon=ft.Icons.SEND_ROUNDED, on_click=отправить,
        style=ft.ButtonStyle(shape=ft.StadiumBorder(), padding=ft.Padding.symmetric(horizontal=28, vertical=18)),
    )
    панель_отправки = ft.Container(
        key="отправка",
        content=ft.Column(
            [
                ft.Container(
                    content=поле, padding=ft.Padding.symmetric(horizontal=20, vertical=18), border_radius=24,
                    bgcolor=ft.Colors.SURFACE_CONTAINER_LOW, border=ft.Border.all(1, прозрачность(0.5, ft.Colors.OUTLINE_VARIANT)),
                ),
                ft.Row([счётчик], alignment=ft.MainAxisAlignment.END),
                дорожка,
                ft.Row([кнопка], alignment=ft.MainAxisAlignment.CENTER),
            ],
            spacing=12, horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
        ),
    )

    # --- приём
    пусто = ft.Text("Нажмите на шар — и он будет слушать.\nСообщения появятся здесь.", size=13, text_align=ft.TextAlign.CENTER, color=прозрачность(0.7, ft.Colors.ON_SURFACE_VARIANT))
    лента = ft.ListView(spacing=12, expand=True, controls=[ft.Container(пусто, alignment=ft.Alignment.CENTER, padding=30)])
    панель_приёма = ft.Container(key="приём", content=лента, expand=True)

    def начать_слушать():
        try:
            эфир.слушать(ключ.value, РЕЖИМЫ[состояние["несущая"]][0])
            сказать("слушаю эфир…")
        except Exception as ошибка:  # noqa: BLE001
            сказать(f"микрофон недоступен: {ошибка}", важно=True)

    def переключить_слух():
        if эфир.слушает:
            эфир.замолчать()
            сказать("тишина")
        elif ключ_есть():
            начать_слушать()
        page.update()

    # --- шар и переключатель режимов
    шар = Шар(lambda _: отправить() if состояние["режим"] == "отправка" else переключить_слух())
    панели = ft.AnimatedSwitcher(
        панель_отправки, duration=380, reverse_duration=200, transition=ft.AnimatedSwitcherTransition.FADE,
        switch_in_curve=ВЫЕЗД, expand=True,
    )

    ШИРИНА_ПЕРЕКЛЮЧАТЕЛЯ = 260
    бегунок = ft.Container(
        width=ШИРИНА_ПЕРЕКЛЮЧАТЕЛЯ / 2 - 4, height=36, left=4, top=4, border_radius=18, bgcolor=ft.Colors.SURFACE,
        shadow=ft.BoxShadow(blur_radius=12, color=прозрачность(0.12, ft.Colors.SHADOW), offset=ft.Offset(0, 3)),
        animate_position=ft.Animation(380, ft.AnimationCurve.EASE_OUT_BACK),
    )
    подписи = {}

    def вкладка(режим, текст):
        подписи[режим] = ft.Text(текст, size=14, weight=ft.FontWeight.W_500, animate_opacity=250)
        return ft.Container(
            content=подписи[режим], alignment=ft.Alignment.CENTER, width=ШИРИНА_ПЕРЕКЛЮЧАТЕЛЯ / 2, height=44,
            on_click=lambda _: выбрать(режим), border_radius=22,
        )

    def выбрать(режим):
        if состояние["режим"] == режим:
            return
        состояние["режим"] = режим
        бегунок.left = 4 if режим == "отправка" else ШИРИНА_ПЕРЕКЛЮЧАТЕЛЯ / 2
        for имя, подпись in подписи.items():
            подпись.opacity = 1 if имя == режим else 0.45
        панели.content = панель_отправки if режим == "отправка" else панель_приёма
        if режим == "отправка" and эфир.слушает:
            эфир.замолчать()
        сказать("" if режим == "отправка" else ("слушаю эфир…" if эфир.слушает else "нажмите на шар"))
        page.update()

    переключатель = ft.Container(
        width=ШИРИНА_ПЕРЕКЛЮЧАТЕЛЯ, height=44, border_radius=22, bgcolor=ft.Colors.SURFACE_CONTAINER_HIGHEST,
        content=ft.Stack([бегунок, ft.Row([вкладка("отправка", "Отправить"), вкладка("приём", "Слушать")], spacing=0)]),
    )
    подписи["приём"].opacity = 0.45

    page.add(
        ft.Container(
            expand=True,
            gradient=ft.LinearGradient(begin=ft.Alignment.TOP_CENTER, end=ft.Alignment.BOTTOM_CENTER, colors=[ft.Colors.SURFACE, ft.Colors.SURFACE_CONTAINER_LOW]),
            padding=ft.Padding.only(left=28, right=28, top=36, bottom=24),
            content=ft.Column(
                [
                    заголовок,
                    ft.Container(height=18),
                    переключатель,
                    шар.вид,
                    ft.Container(статус, height=22, alignment=ft.Alignment.CENTER),
                    ft.Container(height=8),
                    панели,
                    ft.Row([ключ, чип_полосы], spacing=10),
                ],
                horizontal_alignment=ft.CrossAxisAlignment.CENTER, spacing=10, expand=True,
            ),
        )
    )

    # --- общий цикл анимации: читает состояние звука и двигает интерфейс
    async def цикл():
        следующий_вдох = 0.0
        следующий_круг = 0.0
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
                дорожка.opacity = 1
                полоска.width = max(0.0, min(1.0, доля)) * (дорожка.width or (page.width or 460) - 56)
                шар.ядро.scale = 1.04 + 0.03 * np.sin(сейчас * 9)
                осталось = эфир.конец_передачи - сейчас
                сказать(f"шепчу… ещё {осталось:.0f} с")
            elif слушает:
                шар.значок_("слух")
                шар.ядро.scale = 0.96 + 0.3 * эфир.уровень
                if эфир.уровень > 0.55 and сейчас >= следующий_круг:
                    круг = шар.круг()
                    круг.update()
                    await asyncio.sleep(0.03)
                    шар.разлететься(круг)
                    следующий_круг = сейчас + 0.8
            else:
                шар.значок_(состояние["режим"])
                шар.ядро.scale = 1

            if была_передача and not передаёт:
                дорожка.opacity = 0
                полоска.width = 0
                сказать("отправлено — тишина вернулась")
            была_передача = передаёт

            if not передаёт and сейчас >= следующий_вдох:
                шар.дышать()
                следующий_вдох = сейчас + 2.4

            while not эфир.ошибки.empty():
                сказать(эфир.ошибки.get(), важно=True)

            новые = []
            while not эфир.входящие.empty():
                время, текст = эфир.входящие.get()
                if лента.controls and лента.controls[0].content is пусто:
                    лента.controls.clear()
                к = карточка(время, текст)
                лента.controls.insert(0, к)
                новые.append(к)
            if новые:
                сказать("поймал сообщение")
                волна = [шар.круг() for _ in range(3)]
                page.update()
                await asyncio.sleep(0.05)
                for к in новые:
                    к.opacity, к.offset = 1, ft.Offset(0, 0)
                for гнездо in волна:
                    шар.разлететься(гнездо)

            page.update()
            await asyncio.sleep(0.08)

    page.data = {"эфир": эфир, "выбрать": выбрать, "поле": поле, "ключ": ключ, "пересчитать": пересчитать}
    page.on_close = lambda _: эфир.замолчать()
    page.run_task(цикл)


if __name__ == "__main__":
    ft.run(main)
