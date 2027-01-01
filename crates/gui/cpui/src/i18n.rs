//! English/Chinese/Spanish/French/German/Russian strings, ported from the
//! reference app's `locales/app.yml`.

/// A language the interface can be shown in.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Language {
    #[default]
    En,
    Zh,
    Es,
    Fr,
    De,
    Ru,
}

impl Language {
    pub const ALL: [Language; 6] =
        [Language::En, Language::Zh, Language::Es, Language::Fr, Language::De, Language::Ru];

    /// The locale tag, as nsh writes it in the config.
    pub fn tag(self) -> &'static str {
        match self {
            Language::En => "en",
            Language::Zh => "zh-CN",
            Language::Es => "es",
            Language::Fr => "fr",
            Language::De => "de",
            Language::Ru => "ru",
        }
    }

    /// The name shown in the settings, in the language itself.
    pub fn name(self) -> &'static str {
        match self {
            Language::En => "English",
            Language::Zh => "中文",
            Language::Es => "Español",
            Language::Fr => "Français",
            Language::De => "Deutsch",
            Language::Ru => "Русский",
        }
    }

    /// The language of a config value; anything unknown is English.
    pub fn parse(value: &str) -> Language {
        match value {
            "zh" | "zh-CN" => Language::Zh,
            "es" => Language::Es,
            "fr" => Language::Fr,
            "de" => Language::De,
            "ru" => Language::Ru,
            _ => Language::En,
        }
    }

    /// The value the config keeps: empty for English, as nsh writes it, and
    /// `zh` for Chinese, not the `zh-CN` locale tag.
    pub fn config_value(self) -> String {
        match self {
            Language::En => String::new(),
            Language::Zh => "zh".to_owned(),
            other => other.tag().to_owned(),
        }
    }

    fn index(self) -> usize {
        match self {
            Language::En => 0,
            Language::Zh => 1,
            Language::Es => 2,
            Language::Fr => 3,
            Language::De => 4,
            Language::Ru => 5,
        }
    }
}

/// The translations, by the English source string.
const TRANSLATIONS: &[(&str, [&str; 6])] = &[
    ("Gallery", ["Gallery", "曲库", "Biblioteca", "Galerie", "Mediathek", "Библиотека"]),
    ("Search", ["Search", "搜索", "Buscar", "Rechercher", "Suche", "Поиск"]),
    ("Lyrics", ["Lyrics", "歌词", "Letras", "Paroles", "Songtext", "Тексты песен"]),
    ("Settings", ["Settings", "设置", "Ajustes", "Paramètres", "Einstellungen", "Настройки"]),
    ("About", ["About", "关于", "Acerca de", "À propos", "Über", "О программе"]),
    ("Title", ["Title", "标题", "Título", "Titre", "Titel", "Название"]),
    ("Artist", ["Artist", "艺术家", "Artista", "Artiste", "Künstler", "Исполнитель"]),
    ("Unknown", ["Unknown", "未知", "Desconocido", "Inconnu", "Unbekannt", "Неизвестно"]),
    ("No song", ["No song", "无歌曲", "Sin canción", "Aucun titre", "Kein Titel", "Нет песни"]),
    ("Artist:", ["Artist:", "艺术家：", "Artista:", "Artiste :", "Künstler:", "Исполнитель:"]),
    ("Title:", ["Title:", "歌曲：", "Título:", "Titre :", "Titel:", "Название:"]),
    ("Duration", ["Duration", "时长", "Duración", "Durée", "Dauer", "Длительность"]),
    (
        "Search songs or artists...",
        [
            "Search songs or artists...",
            "搜索歌曲或艺术家…",
            "Buscar canciones o artistas…",
            "Rechercher des titres ou artistes…",
            "Titel oder Künstler suchen…",
            "Поиск песен или исполнителей…",
        ],
    ),
    (
        "Type to search your music",
        [
            "Type to search your music",
            "输入关键词开始搜索",
            "Escribe para buscar música",
            "Saisissez pour rechercher",
            "Musik zum Suchen eingeben",
            "Введите запрос для поиска музыки",
        ],
    ),
    (
        "No songs found in this folder",
        [
            "No songs found in this folder",
            "此文件夹中没有歌曲",
            "No hay canciones en esta carpeta",
            "Aucun titre dans ce dossier",
            "Keine Titel in diesem Ordner",
            "В этой папке нет песен",
        ],
    ),
    (
        "Reading your music library…",
        [
            "Reading your music library…",
            "正在读取音乐库…",
            "Leyendo tu biblioteca…",
            "Lecture de la bibliothèque…",
            "Musikbibliothek wird gelesen…",
            "Чтение фонотеки…",
        ],
    ),
    (
        "Choose a folder with MP3, FLAC, WAV or OGG files",
        [
            "Choose a folder with MP3, FLAC, WAV or OGG files",
            "选择包含 MP3、FLAC、WAV 或 OGG 文件的文件夹",
            "Elige una carpeta con archivos MP3, FLAC, WAV u OGG",
            "Choisissez un dossier contenant des fichiers MP3, FLAC, WAV ou OGG",
            "Ordner mit MP3-, FLAC-, WAV- oder OGG-Dateien wählen",
            "Выберите папку с файлами MP3, FLAC, WAV или OGG",
        ],
    ),
    ("Playback", ["Playback", "播放", "Reproducción", "Lecture", "Wiedergabe", "Воспроизведение"]),
    ("Window", ["Window", "窗口", "Ventana", "Fenêtre", "Fenster", "Окно"]),
    (
        "Keep in system tray when closing",
        [
            "Keep in system tray when closing",
            "关闭窗口时保留在系统托盘",
            "Mantener en la bandeja del sistema al cerrar",
            "Garder dans la zone de notification à la fermeture",
            "Beim Schließen im Infobereich behalten",
            "Оставлять в системном трее при закрытии",
        ],
    ),
    (
        "Music directory",
        [
            "Music directory",
            "音乐文件夹",
            "Carpeta de música",
            "Dossier musical",
            "Musikordner",
            "Папка с музыкой",
        ],
    ),
    ("Browse…", ["Browse…", "浏览…", "Examinar…", "Parcourir…", "Durchsuchen…", "Обзор…"]),
    (
        "Spectrum display",
        [
            "Spectrum display",
            "频谱显示",
            "Mostrar espectro",
            "Afficher le spectre",
            "Spektrum anzeigen",
            "Показывать спектр",
        ],
    ),
    ("Appearance", ["Appearance", "外观", "Apariencia", "Apparence", "Darstellung", "Внешний вид"]),
    (
        "Follow system theme",
        [
            "Follow system theme",
            "跟随系统主题",
            "Seguir tema del sistema",
            "Suivre le thème système",
            "Systemdesign folgen",
            "Следовать теме системы",
        ],
    ),
    ("Language", ["Language", "语言", "Idioma", "Langue", "Sprache", "Язык"]),
    (
        "{count} results found",
        [
            "{count} results found",
            "找到 {count} 个结果",
            "{count} resultados",
            "{count} résultats",
            "{count} Ergebnisse",
            "Найдено: {count}",
        ],
    ),
    (
        "No song selected",
        [
            "No song selected",
            "尚未选择歌曲",
            "Ninguna canción seleccionada",
            "Aucun titre sélectionné",
            "Kein Titel ausgewählt",
            "Песня не выбрана",
        ],
    ),
    (
        "Edit metadata…",
        [
            "Edit metadata…",
            "编辑元数据…",
            "Editar metadatos…",
            "Modifier les métadonnées…",
            "Metadaten bearbeiten…",
            "Изменить метаданные…",
        ],
    ),
    (
        "Delete song…",
        [
            "Delete song…",
            "删除歌曲…",
            "Eliminar canción…",
            "Supprimer le titre…",
            "Titel löschen…",
            "Удалить песню…",
        ],
    ),
    (
        "Edit song metadata",
        [
            "Edit song metadata",
            "编辑歌曲元信息",
            "Editar metadatos",
            "Modifier les métadonnées",
            "Song-Metadaten bearbeiten",
            "Изменить метаданные песни",
        ],
    ),
    ("Song title", ["Song title", "歌曲名", "Título", "Titre", "Songtitel", "Название песни"]),
    ("Album", ["Album", "专辑", "Álbum", "Album", "Album", "Альбом"]),
    (
        "Album cover",
        ["Album cover", "专辑封面", "Portada", "Pochette", "Albumcover", "Обложка альбома"],
    ),
    (
        "Select cover image",
        [
            "Select cover image",
            "选择封面图片",
            "Elegir portada",
            "Choisir une pochette",
            "Coverbild auswählen",
            "Выбрать обложку",
        ],
    ),
    (
        "Select LRC file",
        [
            "Select LRC file",
            "选择 LRC 歌词文件",
            "Elegir archivo LRC",
            "Choisir un fichier LRC",
            "LRC-Datei auswählen",
            "Выбрать файл LRC",
        ],
    ),
    ("Cancel", ["Cancel", "取消", "Cancelar", "Annuler", "Abbrechen", "Отмена"]),
    ("Save", ["Save", "保存", "Guardar", "Enregistrer", "Speichern", "Сохранить"]),
    (
        "Delete this song?",
        [
            "Delete this song?",
            "删除这首歌曲？",
            "¿Eliminar esta canción?",
            "Supprimer ce titre ?",
            "Diesen Titel löschen?",
            "Удалить эту песню?",
        ],
    ),
    (
        "Delete song",
        [
            "Delete song",
            "删除歌曲",
            "Eliminar canción",
            "Supprimer le titre",
            "Titel löschen",
            "Удалить песню",
        ],
    ),
    (
        "Built by Rodio and NSH",
        [
            "Built by Rodio and NSH",
            "Rodio 和 NSH 构建",
            "Creado con Rodio y NSH",
            "Créé avec Rodio et NSH",
            "Erstellt mit Rodio und NSH",
            "Создано с Rodio и NSH",
        ],
    ),
    ("Built by", ["Built by", "构建者", "Creado por", "Créé par", "Erstellt von", "Автор сборки"]),
    ("and", ["and", "和", "y", "et", "und", "и"]),
    (
        "Music at the speed of a blink, designed for pure simplicity",
        [
            "Music at the speed of a blink, designed for pure simplicity",
            "以眨眼般的速度享受音乐，追求纯粹简洁",
            "Música al instante, diseñada para la simplicidad",
            "La musique en un clin d'œil, toute en simplicité",
            "Musik im Nu, auf pure Einfachheit ausgelegt",
            "Музыка мгновенно, с акцентом на простоту",
        ],
    ),
    ("Author:", ["Author:", "作者：", "Autor:", "Auteur :", "Autor:", "Автор:"]),
    ("Version:", ["Version:", "版本：", "Versión:", "Version :", "Version:", "Версия:"]),
    ("Github", ["Github", "Github", "Github", "Github", "Github", "Github"]),
    (
        "Embedded lyrics",
        [
            "Embedded lyrics",
            "内嵌歌词",
            "Letras incrustadas",
            "Paroles intégrées",
            "Eingebetteter Songtext",
            "Встроенный текст песни",
        ],
    ),
    (
        "No embedded lyrics",
        [
            "No embedded lyrics",
            "没有内嵌歌词",
            "No hay letras incrustadas",
            "Aucune parole intégrée",
            "Keine eingebetteten Songtexte",
            "Встроенный текст отсутствует",
        ],
    ),
    (
        "Existing cover will be kept",
        [
            "Existing cover will be kept",
            "将保留现有封面",
            "Se conservará la portada actual",
            "La pochette actuelle sera conservée",
            "Das vorhandene Cover bleibt erhalten",
            "Текущая обложка будет сохранена",
        ],
    ),
    (
        "Existing lyrics will be kept",
        [
            "Existing lyrics will be kept",
            "将保留现有歌词",
            "Se conservarán las letras actuales",
            "Les paroles actuelles seront conservées",
            "Der vorhandene Songtext bleibt erhalten",
            "Текущий текст будет сохранён",
        ],
    ),
    (
        "Title and artist are required.",
        [
            "Title and artist are required.",
            "歌曲名和艺术家必填。",
            "El título y el artista son obligatorios.",
            "Le titre et l'artiste sont obligatoires.",
            "Titel und Künstler sind erforderlich.",
            "Укажите название и исполнителя.",
        ],
    ),
    (
        "The audio file will be removed from your device.",
        [
            "The audio file will be removed from your device.",
            "此音频文件将从设备中删除。",
            "El archivo de audio se eliminará del dispositivo.",
            "Le fichier audio sera supprimé de votre appareil.",
            "Die Audiodatei wird vom Gerät entfernt.",
            "Аудиофайл будет удалён с устройства.",
        ],
    ),
    (
        "Saving…",
        ["Saving…", "正在保存…", "Guardando…", "Enregistrement…", "Speichern…", "Сохранение…"],
    ),
    (
        "Embedded artwork",
        [
            "Embedded artwork",
            "内嵌封面",
            "Portada incrustada",
            "Pochette intégrée",
            "Eingebettetes Cover",
            "Встроенная обложка",
        ],
    ),
    (
        "No cover image",
        [
            "No cover image",
            "没有封面图片",
            "Sin imagen de portada",
            "Aucune image de pochette",
            "Kein Coverbild",
            "Нет изображения обложки",
        ],
    ),
    (
        "Could not read that image file.",
        [
            "Could not read that image file.",
            "无法读取该图片文件。",
            "No se pudo leer el archivo de imagen.",
            "Impossible de lire ce fichier image.",
            "Bilddatei konnte nicht gelesen werden.",
            "Не удалось прочитать файл изображения.",
        ],
    ),
    (
        "Could not read that LRC file.",
        [
            "Could not read that LRC file.",
            "无法读取该 LRC 文件。",
            "No se pudo leer el archivo LRC.",
            "Impossible de lire ce fichier LRC.",
            "LRC-Datei konnte nicht gelesen werden.",
            "Не удалось прочитать файл LRC.",
        ],
    ),
    ("Volume", ["Volume", "音量", "Volumen", "Volume", "Lautstärke", "Громкость"]),
    (
        "Playback progress",
        [
            "Playback progress",
            "播放进度",
            "Progreso de reproducción",
            "Progression de lecture",
            "Wiedergabefortschritt",
            "Ход воспроизведения",
        ],
    ),
    (
        "Repeat current track",
        [
            "Repeat current track",
            "单曲循环",
            "Repetir pista actual",
            "Répéter le titre actuel",
            "Aktuellen Titel wiederholen",
            "Повтор текущей песни",
        ],
    ),
    (
        "Previous track",
        [
            "Previous track",
            "上一首",
            "Pista anterior",
            "Titre précédent",
            "Vorheriger Titel",
            "Предыдущий трек",
        ],
    ),
    ("Play", ["Play", "播放", "Reproducir", "Lire", "Wiedergabe", "Воспроизвести"]),
    ("Pause", ["Pause", "暂停", "Pausar", "Pause", "Pause", "Пауза"]),
    (
        "Next track",
        [
            "Next track",
            "下一首",
            "Pista siguiente",
            "Titre suivant",
            "Nächster Titel",
            "Следующий трек",
        ],
    ),
    (
        "Shuffle",
        ["Shuffle", "随机播放", "Aleatorio", "Aléatoire", "Zufallswiedergabe", "Перемешать"],
    ),
    (
        "Toggle theme",
        [
            "Toggle theme",
            "切换主题",
            "Cambiar tema",
            "Changer de thème",
            "Design umschalten",
            "Переключить тему",
        ],
    ),
    (
        "Hide window",
        ["Hide window", "隐藏窗口", "Hide window", "Hide window", "Hide window", "Hide window"],
    ),
    (
        "Main content",
        ["Main content", "主内容", "Main content", "Main content", "Main content", "Main content"],
    ),
    (
        "Show window",
        ["Show window", "显示窗口", "Show window", "Show window", "Show window", "Show window"],
    ),
    (
        "Rescan songs",
        [
            "Rescan songs",
            "重新扫描歌曲",
            "Rescan songs",
            "Rescan songs",
            "Rescan songs",
            "Rescan songs",
        ],
    ),
    ("Exit", ["Exit", "退出", "Exit", "Exit", "Exit", "Exit"]),
    (
        "Version {}",
        ["Version {}", "版本 {}", "Versión {}", "Version {}", "Version {}", "Версия {}"],
    ),
    ("Updates", ["Updates", "更新", "Actualizaciones", "Mises à jour", "Updates", "Обновления"]),
    (
        "Check for updates",
        [
            "Check for updates",
            "检查更新",
            "Buscar actualizaciones",
            "Rechercher les mises à jour",
            "Nach Updates suchen",
            "Проверить обновления",
        ],
    ),
    (
        "Download update",
        [
            "Download update",
            "下载更新",
            "Descargar actualización",
            "Télécharger la mise à jour",
            "Update herunterladen",
            "Скачать обновление",
        ],
    ),
    (
        "Install update",
        [
            "Install update",
            "安装更新",
            "Instalar actualización",
            "Installer la mise à jour",
            "Update installieren",
            "Установить обновление",
        ],
    ),
    (
        "Release notes",
        [
            "Release notes",
            "发行说明",
            "Notas de la versión",
            "Notes de version",
            "Versionshinweise",
            "Заметки о выпуске",
        ],
    ),
    (
        "Skip this version",
        [
            "Skip this version",
            "跳过此版本",
            "Omitir esta versión",
            "Ignorer cette version",
            "Diese Version überspringen",
            "Пропустить эту версию",
        ],
    ),
    (
        "Automatically check for updates",
        [
            "Automatically check for updates",
            "自动检查更新",
            "Buscar actualizaciones automáticamente",
            "Vérifier automatiquement les mises à jour",
            "Automatisch nach Updates suchen",
            "Автоматически проверять обновления",
        ],
    ),
    (
        "Checking for updates...",
        [
            "Checking for updates...",
            "正在检查更新...",
            "Buscando actualizaciones...",
            "Recherche de mises à jour...",
            "Suche nach Updates...",
            "Проверка обновлений...",
        ],
    ),
    (
        "You're up to date.",
        [
            "You're up to date.",
            "已是最新版本。",
            "Estás al día.",
            "Vous êtes à jour.",
            "Du bist auf dem neuesten Stand.",
            "У вас последняя версия.",
        ],
    ),
    (
        "Version {} is available for download.",
        [
            "Version {} is available for download.",
            "版本 {} 现已可下载。",
            "La versión {} está disponible para descargar.",
            "La version {} est disponible au téléchargement.",
            "Version {} kann heruntergeladen werden.",
            "Версия {} доступна для загрузки.",
        ],
    ),
    (
        "Downloading update...",
        [
            "Downloading update...",
            "正在下载更新...",
            "Descargando actualización...",
            "Téléchargement de la mise à jour...",
            "Lade Update herunter...",
            "Скачивание обновления...",
        ],
    ),
    (
        "Update downloaded and ready to install.",
        [
            "Update downloaded and ready to install.",
            "更新已下载，可开始安装。",
            "Actualización descargada y lista para instalar.",
            "Mise à jour téléchargée, prête à installer.",
            "Update heruntergeladen und bereit zur Installation.",
            "Обновление скачано и готово к установке.",
        ],
    ),
    (
        "Update check failed.",
        [
            "Update check failed.",
            "更新检查失败。",
            "Error al buscar actualizaciones.",
            "Échec de la vérification des mises à jour.",
            "Aktualisierungssuche fehlgeschlagen.",
            "Не удалось проверить обновления.",
        ],
    ),
    (
        "Check for the latest version of Zeedle.",
        [
            "Check for the latest version of Zeedle.",
            "检查 Zeedle 的最新版本。",
            "Busca la última versión de Zeedle.",
            "Recherchez la dernière version de Zeedle.",
            "Nach der neuesten Zeedle-Version suchen.",
            "Проверьте последнюю версию Zeedle.",
        ],
    ),
];

/// Translates `key` into `language`, falling back to the key itself.
pub fn tr(language: Language, key: &str) -> &'static str {
    TRANSLATIONS
        .iter()
        .find(|(source, _)| *source == key)
        .map_or("", |(_, lines)| lines[language.index()])
}

#[cfg(test)]
mod tests {
    use super::{Language, tr};

    #[test]
    fn every_key_has_every_language() {
        for (key, lines) in super::TRANSLATIONS {
            assert_ne!(*key, "");
            for line in lines {
                assert_ne!(*line, "", "{key} misses a language");
            }
        }
    }

    #[test]
    fn translates_and_falls_back() {
        assert_eq!(tr(Language::En, "Gallery"), "Gallery");
        assert_eq!(tr(Language::Zh, "Gallery"), "曲库");
        assert_eq!(tr(Language::Ru, "Play"), "Воспроизвести");
        assert_eq!(tr(Language::En, "not a key"), "");
    }

    #[test]
    fn parses_config_values() {
        assert_eq!(Language::parse(""), Language::En);
        assert_eq!(Language::parse("zh"), Language::Zh);
        assert_eq!(Language::parse("zh-CN"), Language::Zh);
        assert_eq!(Language::parse("de"), Language::De);
        assert_eq!(Language::parse("??"), Language::En);
        assert_eq!(Language::Zh.config_value(), "zh");
        assert_eq!(Language::En.config_value(), "");
    }
}
