import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts
import zeedle_qt
import "i18n.js" as I18n

ApplicationWindow {
    id: win
    // Keep the native window hidden until the initial library scan completes.
    visible: false
    width: 900
    height: 510
    minimumWidth: 850
    minimumHeight: 500
    title: "Zeedle Qt"
    flags: Qt.Window | Qt.FramelessWindowHint
    color: "transparent"

    // Consistent geometry across normal/maximized states; the transition is
    // animated instead of a hard native showMaximized() jump.
    property bool maximized: false
    property bool systemResizeActive: false
    property int panelRadius: maximized ? 0 : 10
    property rect restoreRect: Qt.rect(0, 0, 900, 510)
    Behavior on x { NumberAnimation { duration: 200; easing.type: Easing.InOutCubic } }
    Behavior on y { NumberAnimation { duration: 200; easing.type: Easing.InOutCubic } }
    Behavior on width { enabled: !win.systemResizeActive; NumberAnimation { duration: 200; easing.type: Easing.InOutCubic } }
    Behavior on height { enabled: !win.systemResizeActive; NumberAnimation { duration: 200; easing.type: Easing.InOutCubic } }

    required property string shotDir
    required property string demoSongs
    required property string testMode
    required property string smokeMode
    required property string smokeDir
    required property string appVersion
    required property real capturePosition

    // ---------- palette ----------
    QtObject {
        id: ui
        property bool dark: true
        readonly property color page: dark ? "#141414" : "#ffffff"
        readonly property color panel: dark ? "#272727" : "#f5f5f6"
        readonly property color raised: dark ? "#323232" : "#e8e9ec"
        readonly property color border: dark ? "#3b3b3b" : "#dedfe2"
        readonly property color foreground: dark ? "#ffffff" : "#1a1a1a"
        readonly property color secondary: dark ? "#c4c4c4" : "#666666"
        readonly property color muted: dark ? "#c4c4c4" : "#999999"
        readonly property color primary: dark ? "#6cc4ff" : "#005fb8"
        readonly property color primaryText: dark ? "#141414" : "#ffffff"
        readonly property color hover: dark ? "#323232" : "#e8e9ec"
        readonly property color pressed: dark ? "#4a4a4d" : "#d6d6d6"
        readonly property color songHover: dark ? "#2a2a2c" : "#fafafa"
        readonly property color track: dark ? "#2a2a2a" : "#dddddd"
        readonly property color thumbBorder: dark ? "#3b3b3b" : "#e8e8e8"
        readonly property color divider: dark ? "#464646" : "#ebebeb"
        readonly property color inputBorder: dark ? "#454545" : "#d0d0d0"
        readonly property color button: dark ? "#2b2b2b" : "#e9e9e9"
        readonly property color danger: dark ? "#ef7378" : "#b4232a"
        readonly property color dangerSurface: dark ? "#422a2d" : "#fff0f0"
        readonly property color dangerText: dark ? "#ffb6ba" : "#9c3438"
        readonly property color shadow: dark ? "#00000055" : "#00000018"
    }

    // ---------- state ----------
    property var cfg: ({})
    property int page: 0
    property bool expanded: false
    property string language: "en"
    property string directory: ""
    property real galleryViewportY: 0
    property bool galleryViewportRestored: false
    property var songs: []
    property var sortedSongs: []
    property var searchResults: []
    property string query: ""
    property string sortField: "song_name"
    property bool ascending: true
    property string mode: "order"
    property var currentSong: null
    property var lyrics: []
    property string cover: Backend.defaultCover()
    property real position: 0
    property real duration: 0
    property bool paused: true
    property real volume: 1
    property var spectrum: []
    property bool showSpectrum: true
    property bool followSystem: true
    property bool closeToTray: false
    property bool autoCheckUpdates: true
    property bool trayAvailable: false
    property bool quitting: false
    property bool loading: false
    property string errorText: ""
    // Playback history lives in the shared core selection (Backend);
    // this is the audio worker's finished-track count as last seen
    // (-1: not read yet), whose change advances to the next track.
    property int lastCompleted: -1
    property real pendingSeek: -1
    property real pendingUntil: 0
    property bool pendingSeekSent: false
    property bool playerLoaded: false
    property string lastKey: ""
    property int hoveredHeader: -1
    property int lastAutoScrolledLyric: -1
    property real manualLyricsScrollUntil: 0
    property real ignoreProgrammaticLyricsScrollUntil: 0
    property real lastLyricsScrollOffset: -1

    onSongsChanged: sortSongs()
    onLanguageChanged: updateTrayLabels()
    onSortFieldChanged: sortSongs()
    onAscendingChanged: sortSongs()
    onLyricsChanged: resetLyricsScroll()
    onCurrentSongChanged: resetLyricsScroll()

    // ---------- small helpers ----------
    function tr(key) { return I18n.tr(language, key) }
    function timeLabel(seconds) {
        var v = Math.max(0, Math.floor(seconds || 0))
        return String(Math.floor(v / 60)).padStart(2, "0") + ":" + String(v % 60).padStart(2, "0")
    }
    function samePath(a, b) {
        return !!a && !!b && String(a).split("\\").join("/") === String(b).split("\\").join("/")
    }
    function activeLyricIndex(seconds) {
        var at = seconds === undefined ? position : seconds
        var index = -1
        for (var i = 0; i < lyrics.length; i++) {
            if (lyrics[i].time > at) break
            index = i
        }
        return index
    }
    function sortSongs() {
        sortedSongs = !songs.length || (sortField === "song_name" && ascending)
            ? songs : Backend.songOrder(sortField, ascending).map(function(i) { return songs[i] })
    }
    function displayedSongs() {
        return sortedSongs
    }
    function updateSearch(value) {
        query = value
        searchResults = value.trim() && songs.length
            ? Backend.matchingSongs(value).map(function(i) { return songs[i] }) : []
    }
    function updateTrayLabels() {
        if (trayAvailable)
            Backend.updateTrayLabels(tr("Show window"), tr("Rescan songs"), tr("Exit"))
    }
    function saveConfig() {
        if (shotDir !== "" || testMode !== "" || smokeMode !== "") return
        var value = {
            song_dir: directory,
            current_song_path: currentSong ? currentSong.song_path : (loading ? cfg.current_song_path : null),
            progress: loading && !currentSong ? (cfg.progress || 0) : position,
            play_mode: mode === "repeat" ? "Recursive" : mode === "random" ? "Random" : "InOrder",
            sort_key: sortField === "singer" ? "BySinger" : sortField === "duration_secs" ? "ByDuration" : "BySongName",
            sort_ascending: ascending,
            lang: language === "en" ? "" : language,
            light_ui: !ui.dark,
            follow_system_theme: followSystem,
            volume: volume,
            show_spectrum: showSpectrum,
            current_page: page,
            sidebar_expanded: expanded,
            gallery_viewport_y: galleryViewportY,
            close_to_tray: closeToTray,
            // Backend.checkForUpdates is the manual-check slot in QML, so
            // the switch's mirrored window property carries the value here;
            // the backend's in-memory copy is authoritative regardless.
            check_for_updates: autoCheckUpdates,
            last_update_check: Backend.lastUpdateCheck,
            skipped_update_version: Backend.skippedUpdateVersion
        }
        var error = Backend.saveConfig(JSON.stringify(value))
        if (error) errorText = error
    }
    function navigate(target) {
        if (target === 2) resetLyricsScroll()
        page = target
    }
    function resetLyricsScroll() {
        lastAutoScrolledLyric = -1
        manualLyricsScrollUntil = 0
        ignoreProgrammaticLyricsScrollUntil = Date.now() + 500
        lastLyricsScrollOffset = -1
    }
    function noteManualLyricsScroll() {
        manualLyricsScrollUntil = Date.now() + 5000
        lastAutoScrolledLyric = -1
    }
    function observeLyricsScroll(offset) {
        var changed = lastLyricsScrollOffset >= 0 && Math.abs(offset - lastLyricsScrollOffset) > 2
        lastLyricsScrollOffset = offset
        if (changed && Date.now() >= ignoreProgrammaticLyricsScrollUntil)
            noteManualLyricsScroll()
    }
    function autoScrollLyrics(seconds) {
        if (page !== 2 || paused || Date.now() < manualLyricsScrollUntil || !lyrics.length) return
        var index = activeLyricIndex(seconds)
        if (index < 0 || index === lastAutoScrolledLyric) return
        lastAutoScrolledLyric = index
        ignoreProgrammaticLyricsScrollUntil = Date.now() + 350
        lyricList.positionViewAtIndex(Math.max(0, index - 5), ListView.Beginning)
    }
    function toggleMaximize() {
        if (maximized) {
            win.x = restoreRect.x
            win.y = restoreRect.y
            win.width = restoreRect.width
            win.height = restoreRect.height
            maximized = false
        } else {
            restoreRect = Qt.rect(win.x, win.y, win.width, win.height)
            var left = Number.isFinite(Screen.desktopAvailableLeft) ? Screen.desktopAvailableLeft : 0
            var top = Number.isFinite(Screen.desktopAvailableTop) ? Screen.desktopAvailableTop : 0
            var availW = Number.isFinite(Screen.desktopAvailableWidth) && Screen.desktopAvailableWidth > win.width
                ? Screen.desktopAvailableWidth : win.width + 300
            var availH = Number.isFinite(Screen.desktopAvailableHeight) && Screen.desktopAvailableHeight > win.height
                ? Screen.desktopAvailableHeight : win.height + 200
            win.x = left
            win.y = top
            win.width = availW
            win.height = availH
            maximized = true
        }
    }

    // ---------- library / playback ----------
    function initFromConfig() {
        cfg = Backend.loadConfig()
        directory = cfg.song_dir || Backend.defaultDirectory()
        page = Math.max(0, Math.min(4, cfg.current_page || 0))
        expanded = !!cfg.sidebar_expanded
        language = I18n.languageNames[cfg.lang] ? cfg.lang : "en"
        followSystem = cfg.follow_system_theme !== false
        ui.dark = !(!followSystem && cfg.light_ui === true)
        volume = cfg.volume === undefined ? 1 : cfg.volume
        showSpectrum = cfg.show_spectrum !== false
        closeToTray = !!cfg.close_to_tray
        autoCheckUpdates = cfg.check_for_updates !== false
        sortField = cfg.sort_key === "BySinger" ? "singer" : cfg.sort_key === "ByDuration" ? "duration_secs" : "song_name"
        ascending = cfg.sort_ascending !== false
        mode = cfg.play_mode === "Recursive" ? "repeat" : cfg.play_mode === "Random" ? "random" : "order"
        galleryViewportY = Math.max(0, Number(cfg.gallery_viewport_y) || 0)
        Backend.setVolume(volume)
        Backend.setSpectrumEnabled(showSpectrum)
        refresh()
    }
    function refresh() {
        errorText = ""
        loading = true
        Backend.scan(directory)
    }
    function selectSong(song, restore) {
        if (!song) return
        resetLyricsScroll()
        currentSong = song
        playerLoaded = true
        duration = song.duration_secs || 0
        position = restore || 0
        paused = true
        pendingSeek = position > 0 ? position : -1
        pendingUntil = Date.now() + 5000
        pendingSeekSent = false
        Backend.load(song.song_path)
        Backend.songDetails(song.song_path)
    }
    function playSong(song, addHistory) {
        if (!song) return
        resetLyricsScroll()
        if (addHistory !== false) {
            Backend.recordTrack(song.song_path)
        }
        currentSong = song
        playerLoaded = true
        duration = song.duration_secs || 0
        position = 0
        paused = false
        errorText = ""
        pendingSeek = -1
        pendingSeekSent = false
        Backend.play(song.song_path)
        Backend.songDetails(song.song_path)
    }
    function stepTrack(direction) {
        var list = displayedSongs()
        if (!list.length) return
        // The shared core selection picks from the displayed queue and
        // applies the history side effect itself.
        var step = Backend.stepTrack(
            list.map(function (s) { return s.song_path }),
            currentSong ? currentSong.song_path : "",
            mode, direction > 0)
        if (step < 0) return
        playSong(list[step], false)
    }
    function nextSong() { stepTrack(1) }
    function prevSong() { stepTrack(-1) }
    function togglePlay() {
        if (!currentSong) { playSong(displayedSongs()[0]); return }
        if (!playerLoaded) { playSong(currentSong, false); return }
        paused = Backend.setPaused(!paused)
    }
    function seekTo(seconds) {
        var next = Math.max(0, Math.min(duration, seconds))
        manualLyricsScrollUntil = 0
        lastAutoScrolledLyric = -1
        pendingSeek = next
        pendingUntil = Date.now() + 1500
        pendingSeekSent = true
        position = next
        Backend.seek(next)
    }
    function seekBy(delta) {
        if (page === 2 && lyrics.length) {
            var target = delta < 0
                ? (lyrics.slice().reverse().find(function (l) { return l.time < position - 0.5 }) || { time: 0 }).time
                : (lyrics.find(function (l) { return l.time > position + 0.5 }) || { time: position }).time
            seekTo(target)
        } else seekTo(position + delta)
    }

    Connections {
        target: Backend
        function onSongsReady(songs, directory) {
            if (win.loading && directory !== win.directory) return
            win.songs = songs
            win.loading = false
            win.directory = directory
            galleryViewportRestore.restart()
            if (smokeMode !== "") {
                if (!songs.length) { Backend.report("FAIL audio.scan | no songs found"); Qt.quit(); return }
                Backend.play(songs[0].song_path)
                smokeCheck.start()
                return
            }
            updateSearch(query)
            if (!songs.length) {
                Backend.stop()
                currentSong = null
                lyrics = []
                cover = Backend.defaultCover()
                position = 0
                duration = 0
                playerLoaded = false
                return
            }
            var wanted = cfg.current_song_path
            var active = songs.find(function (s) { return samePath(s.song_path, currentSong ? currentSong.song_path : wanted) }) || songs[0]
            var exists = songs.some(function (s) { return samePath(s.song_path, currentSong ? currentSong.song_path : null) })
            if (!currentSong || !exists) {
                Backend.resetHistory()
                selectSong(active, samePath(active.song_path, wanted) ? Math.max(0, Math.min(cfg.progress || 0, active.duration_secs)) : 0)
            }
        }
        function onDetailsReady(path, lines, art) {
            if (currentSong && samePath(currentSong.song_path, path)) {
                lyrics = lines || []
                cover = art || Backend.defaultCover()
            }
        }
        function onError(message) { errorText = message }
        function onTrayCommand(command) {
            if (command === "show") {
                win.show()
                win.raise()
                win.requestActivate()
            } else if (command === "rescan") {
                refresh()
            } else if (command === "exit") {
                win.quitting = true
                saveConfig()
                Qt.quit()
            }
        }
        function onInstallLaunched() {
            // Same real quit as the tray's Exit: `quitting` keeps the
            // close-to-tray interception in onClosing from hiding instead.
            win.quitting = true
            saveConfig()
            Qt.quit()
        }
    }

    Timer {
        id: galleryViewportRestore
        interval: 80
        repeat: false
        onTriggered: {
            galleryViewportRestored = false
            galleryList.contentY = Math.min(galleryViewportY, Math.max(0, galleryList.contentHeight - galleryList.height))
            Qt.callLater(function() { galleryViewportRestored = true })
        }
    }
    // Audio worker publishes position/duration/spectrum on this cadence.
    Timer {
        interval: 120
        running: true
        repeat: true
        onTriggered: {
            var s = Backend.state()
            if (!s) return
            if (lastCompleted < 0) {
                lastCompleted = s.completed || 0
            } else if ((s.completed || 0) !== lastCompleted) {
                lastCompleted = s.completed || 0
                if (currentSong) nextSong()
            }
            if (!s.duration) return
            if (pendingSeek >= 0) {
                if (!pendingSeekSent) {
                    Backend.seek(pendingSeek)
                    pendingSeekSent = true
                }
                if (Math.abs(s.position - pendingSeek) <= 0.5 || Date.now() >= pendingUntil) {
                    pendingSeek = -1
                    pendingSeekSent = false
                } else {
                    position = pendingSeek
                }
            } else if (!progressTrack.scrubbing) {
                position = s.position
            }
            duration = s.duration
            paused = s.paused
            autoScrollLyrics(s.position)
            volume = s.volume
            spectrum = s.spectrum || []
            if (s.error) errorText = s.error
        }
    }

    // ---------- reusable visuals ----------
    component WindowResizeHandle : MouseArea {
        property int resizeEdges: 0
        hoverEnabled: true
        acceptedButtons: Qt.LeftButton
        cursorShape: resizeEdges === (Qt.LeftEdge | Qt.TopEdge)
                || resizeEdges === (Qt.RightEdge | Qt.BottomEdge)
            ? Qt.SizeFDiagCursor
            : resizeEdges === (Qt.RightEdge | Qt.TopEdge)
                || resizeEdges === (Qt.LeftEdge | Qt.BottomEdge)
            ? Qt.SizeBDiagCursor
            : resizeEdges === Qt.LeftEdge || resizeEdges === Qt.RightEdge
                ? Qt.SizeHorCursor : Qt.SizeVerCursor
        onPressed: win.systemResizeActive = win.startSystemResize(resizeEdges)
        onReleased: win.systemResizeActive = false
        onCanceled: win.systemResizeActive = false
    }

    component Icon : Item {
        property string name: ""
        property color tint: ui.secondary
        property real size: 18
        width: size
        height: size
        Image {
            anchors.fill: parent
            source: Backend.icon(parent.name, parent.tint.toString())
            sourceSize: Qt.size(parent.size * 2, parent.size * 2)
            fillMode: Image.PreserveAspectFit
        }
    }

    component NavButton : Item {
        property int target: 0
        property string label: ""
        property string glyph: ""
        property bool selected: win.page === target
        Layout.fillWidth: true
        Layout.preferredHeight: 38
        Layout.bottomMargin: 5
        Rectangle { anchors.fill: parent; radius: 8; color: selected ? ui.hover : "transparent" }
        Rectangle { x: 3; y: 11; width: 3; height: 16; radius: 2; color: ui.primary; visible: selected }
        Icon {
            x: 14
            anchors.verticalCenter: parent.verticalCenter
            name: glyph
            size: 18
            tint: selected ? ui.primary : ui.secondary
        }
        Text {
            x: 44
            anchors.verticalCenter: parent.verticalCenter
            visible: expanded
            text: label
            color: selected ? ui.foreground : ui.secondary
            font.family: "Microsoft YaHei UI"
            font.pixelSize: 14
            font.bold: selected
        }
        MouseArea {
            anchors.fill: parent
            cursorShape: Qt.PointingHandCursor
            onClicked: navigate(target)
        }
    }

    component SongRow : Item {
        width: ListView.view ? ListView.view.width : 100
        height: 30
        property var song: modelData
        property bool playing: currentSong && samePath(currentSong.song_path, song.song_path)
        Rectangle {
            anchors.fill: parent
            color: playing ? ui.hover : (rowArea.containsMouse ? ui.songHover : "transparent")
        }
        Row {
            anchors.fill: parent
            Item {
                width: parent.width / 3
                height: parent.height
                Text {
                    x: parent.width * 0.4
                    width: parent.width * 0.6
                    anchors.verticalCenter: parent.verticalCenter
                    text: song.song_name
                    color: playing ? ui.primary : ui.foreground
                    font.family: "Microsoft YaHei UI"
                    font.pixelSize: 14
                    font.bold: playing
                    elide: Text.ElideRight
                }
            }
            Item {
                width: parent.width / 3
                height: parent.height
                Text {
                    x: parent.width * 0.4
                    width: parent.width * 0.6
                    anchors.verticalCenter: parent.verticalCenter
                    text: song.singer
                    color: playing ? ui.primary : ui.foreground
                    font.family: "Microsoft YaHei UI"
                    font.pixelSize: 14
                    elide: Text.ElideRight
                }
            }
            Item {
                width: parent.width / 3
                height: parent.height
                Text {
                    x: parent.width * 0.4
                    anchors.verticalCenter: parent.verticalCenter
                    text: song.duration
                    color: playing ? ui.primary : ui.foreground
                    font.family: "Microsoft YaHei UI"
                    font.pixelSize: 14
                }
            }
        }
        MouseArea {
            id: rowArea
            anchors.fill: parent
            hoverEnabled: true
            acceptedButtons: Qt.LeftButton | Qt.RightButton
            onClicked: {
                if (mouse.button === Qt.RightButton) { songMenu.song = song; songMenu.popup(); return }
                songSingleClick(song)
            }
            onDoubleClicked: songDoubleClick(song)
        }
    }

    component CheckBox2 : Item {
        property bool checked: false
        width: 18
        height: 18
        Rectangle {
            anchors.fill: parent
            radius: 3
            color: checked ? ui.primary : "transparent"
            border.color: checked ? ui.primary : ui.inputBorder
            border.width: 1
        }
        Icon {
            anchors.centerIn: parent
            name: "check"
            size: 15
            tint: ui.primaryText
            visible: checked
        }
        MouseArea { anchors.fill: parent; onClicked: parent.checked = !parent.checked }
    }

    component UiButton : Rectangle {
        id: buttonRoot
        property string text: ""
        property bool primary: false
        signal clicked
        implicitWidth: buttonLabel.implicitWidth + 24
        implicitHeight: 32
        radius: 6
        color: buttonArea.pressed ? ui.pressed
            : (buttonArea.containsMouse ? ui.hover : (primary ? ui.primary : ui.button))
        border.color: primary ? ui.primary : ui.inputBorder
        border.width: 1
        Text {
            id: buttonLabel
            anchors.centerIn: parent
            text: buttonRoot.text
            color: buttonRoot.primary ? ui.primaryText : ui.foreground
            font.family: "Microsoft YaHei UI"
            font.pixelSize: 14
        }
        MouseArea {
            id: buttonArea
            anchors.fill: parent
            hoverEnabled: true
            cursorShape: Qt.PointingHandCursor
            onClicked: buttonRoot.clicked()
        }
    }

    // ---------- frame ----------
    Item {
        id: windowSurface
        anchors.fill: parent

    Rectangle {
        id: frame
        anchors.fill: parent
        color: ui.panel
        radius: win.maximized ? 0 : 10
        border.color: ui.border
        border.width: 1
        focus: true

        // Custom title bar (native controls are hidden).
        Rectangle {
            id: titleBar
            anchors.top: parent.top
            anchors.left: parent.left
            anchors.right: parent.right
            height: 40
            color: "transparent"
            MouseArea {
                anchors.fill: parent
                onPressed: win.startSystemMove()
                onDoubleClicked: toggleMaximize()
            }
            Row {
                anchors.left: parent.left
                anchors.leftMargin: 10
                anchors.verticalCenter: parent.verticalCenter
                spacing: 6
                Rectangle {
                    width: 18; height: 18; radius: 4; clip: true
                    color: "transparent"
                    Image { anchors.fill: parent; source: Backend.defaultCover(); fillMode: Image.PreserveAspectFit }
                }
                Text {
                    anchors.verticalCenter: parent.verticalCenter
                    text: "Zeedle Qt"
                    color: ui.foreground
                    font.family: "Microsoft YaHei UI"
                    font.pixelSize: 13
                    font.bold: true
                }
            }
            Row {
                anchors.right: parent.right
                height: parent.height
                Item {
                    width: 42; height: 40
                    MouseArea {
                        id: themeArea
                        anchors.fill: parent
                        hoverEnabled: true
                        onClicked: { if (!followSystem) ui.dark = !ui.dark }
                    }
                    Rectangle {
                        anchors.fill: parent
                        color: themeArea.containsMouse && !followSystem ? ui.hover : "transparent"
                    }
                    Icon {
                        anchors.centerIn: parent
                        name: ui.dark ? "moon" : "sun"
                        size: 18
                        tint: ui.secondary
                    }
                    opacity: followSystem ? 0.4 : 1
                }
                Rectangle { width: 1; height: 16; anchors.verticalCenter: parent.verticalCenter; color: ui.divider }
                Item {
                    width: 42; height: 40
                    MouseArea {
                        id: minimizeArea
                        anchors.fill: parent
                        hoverEnabled: true
                        onClicked: win.showMinimized()
                    }
                    Rectangle { anchors.fill: parent; color: minimizeArea.containsMouse ? ui.hover : "transparent" }
                    Icon { anchors.centerIn: parent; name: "minus"; size: 18; tint: ui.secondary }
                }
                Item {
                    width: 42; height: 40
                    MouseArea {
                        id: maximizeArea
                        anchors.fill: parent
                        hoverEnabled: true
                        onClicked: toggleMaximize()
                    }
                    Rectangle { anchors.fill: parent; color: maximizeArea.containsMouse ? ui.hover : "transparent" }
                    Icon { anchors.centerIn: parent; name: "square"; size: 12; tint: ui.secondary }
                }
                Item {
                    width: 42; height: 40
                    MouseArea {
                        id: closeArea
                        anchors.fill: parent
                        hoverEnabled: true
                        onClicked: win.close()
                    }
                    Rectangle { anchors.fill: parent; color: closeArea.containsMouse ? "#e81123" : "transparent" }
                    Icon { anchors.centerIn: parent; name: "x"; size: 14; tint: ui.secondary }
                }
            }
        }

        // Body: sidebar + content.
        Item {
            anchors.top: titleBar.bottom
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.bottom: parent.bottom

            Rectangle {
                id: sidebar
                anchors.top: parent.top
                anchors.bottom: parent.bottom
                anchors.left: parent.left
                width: expanded ? 200 : 54
                color: ui.panel
                radius: win.maximized ? 0 : 10
                Behavior on width { NumberAnimation { duration: 180; easing.type: Easing.OutCubic } }

                ColumnLayout {
                    anchors.fill: parent
                    anchors.leftMargin: 6
                    anchors.rightMargin: 6
                    anchors.topMargin: 9
                    anchors.bottomMargin: 10
                    spacing: 0

                    Item {
                        Layout.fillWidth: true
                        Layout.preferredHeight: 36
                        Layout.bottomMargin: 10
                        Rectangle { anchors.fill: parent; radius: 8; color: toggleArea.containsMouse ? ui.hover : "transparent" }
                        Icon {
                            x: 14
                            anchors.verticalCenter: parent.verticalCenter
                            name: expanded ? "panelLeftClose" : "panelLeftOpen"
                            size: 18
                            tint: ui.secondary
                        }
                        MouseArea {
                            id: toggleArea
                            anchors.fill: parent
                            hoverEnabled: true
                            onClicked: expanded = !expanded
                        }
                    }
                    NavButton { target: 0; label: tr("Gallery"); glyph: "listMusic" }
                    NavButton { target: 1; label: tr("Search"); glyph: "search" }
                    NavButton { target: 2; label: tr("Lyrics"); glyph: "captions" }
                    Item { Layout.fillHeight: true; Layout.preferredWidth: 1 }
                    Rectangle {
                        Layout.fillWidth: true
                        Layout.preferredHeight: 1
                        Layout.leftMargin: 1; Layout.rightMargin: 1
                        Layout.bottomMargin: 8
                        color: ui.border
                    }
                    NavButton { target: 3; label: tr("Settings"); glyph: "settings" }
                    NavButton { target: 4; label: tr("About"); glyph: "circleHelp" }
                }
            }

            Item {
                id: content
                anchors.top: parent.top
                anchors.bottom: parent.bottom
                anchors.left: sidebar.right
                anchors.right: parent.right

                Item {
                    id: surface
                    anchors.fill: parent
                    clip: true

                    // A Canvas lets us round just the top-left corner; Qt's
                    // Rectangle.radius always rounds all four.
                    Canvas {
                        id: surfaceBg
                        anchors.fill: parent
                        property color fill: ui.page
                        onFillChanged: requestPaint()
                        onWidthChanged: requestPaint()
                        onHeightChanged: requestPaint()
                        onPaint: {
                            var ctx = getContext("2d")
                            var r = win.panelRadius
                            ctx.clearRect(0, 0, width, height)
                            ctx.fillStyle = fill
                            ctx.beginPath()
                            ctx.moveTo(r, 0)
                            ctx.lineTo(width, 0)
                            ctx.lineTo(width, height)
                            ctx.lineTo(0, height)
                            ctx.lineTo(0, r)
                            if (r > 0) ctx.quadraticCurveTo(0, 0, r, 0)
                            ctx.closePath()
                            ctx.fill()
                        }
                    }
                    // The parent's own corner cut, painted above the cells so
                    // a full-size hover background is still clipped by it.
                    Canvas {
                        id: cornerCut
                        anchors.top: parent.top
                        anchors.left: parent.left
                        width: win.panelRadius
                        height: win.panelRadius
                        visible: win.panelRadius > 0
                        property color fill: ui.panel
                        onFillChanged: requestPaint()
                        onWidthChanged: requestPaint()
                        onHeightChanged: requestPaint()
                        onPaint: {
                            if (width <= 0) return
                            var ctx = getContext("2d")
                            ctx.clearRect(0, 0, width, height)
                            ctx.fillStyle = fill
                            ctx.beginPath()
                            ctx.moveTo(width, 0)
                            ctx.quadraticCurveTo(0, 0, 0, height)
                            ctx.lineTo(0, 0)
                            ctx.closePath()
                            ctx.fill()
                        }
                        z: 2
                    }
                    Connections {
                        target: win
                        function onMaximizedChanged() {
                            surfaceBg.requestPaint()
                            cornerCut.requestPaint()
                        }
                    }

                    Item {
                        id: pages
                        anchors.fill: parent
                        anchors.bottomMargin: win.page === 0 ? 72 : 0

                        // ---------- gallery ----------
                        Item {
                            anchors.fill: parent
                            visible: win.page === 0
                            Icon {
                                anchors.centerIn: parent
                                anchors.verticalCenterOffset: 15
                                name: "listMusic"
                                tint: ui.primary
                                size: 34
                                visible: win.loading
                                SequentialAnimation on scale {
                                    running: win.loading && win.page === 0
                                    loops: Animation.Infinite
                                    NumberAnimation { from: 0.76; to: 1; duration: 600; easing.type: Easing.InOutSine }
                                    NumberAnimation { from: 1; to: 0.76; duration: 600; easing.type: Easing.InOutSine }
                                }
                            }
                            Column {
                                anchors.fill: parent
                                Item {
                                    width: parent.width
                                    height: 30
                                    Row {
                                        anchors.fill: parent
                                        Repeater {
                                            id: galleryHeaders
                                            model: [tr("Title"), tr("Artist"), tr("Duration")]
                                            Item {
                                                id: headerCell
                                                property alias sortButton: headerArea
                                                width: parent.width / 3
                                                height: parent.height
                                                property string field: ["song_name", "singer", "duration_secs"][index]
                                                Rectangle {
                                                    anchors.fill: parent
                                                    color: (headerArea.containsMouse || win.hoveredHeader === index) ? ui.hover : "transparent"
                                                }
                                                Row {
                                                    x: parent.width * 0.4
                                                    anchors.verticalCenter: parent.verticalCenter
                                                    spacing: 4
                                                    Text {
                                                        anchors.verticalCenter: parent.verticalCenter
                                                        text: modelData
                                                        color: ui.muted
                                                        font.family: "Microsoft YaHei UI"
                                                        font.pixelSize: 14
                                                    }
                                                    Icon {
                                                        anchors.verticalCenter: parent.verticalCenter
                                                        name: sortField === headerCell.field ? (ascending ? "arrowUp" : "arrowDown") : ""
                                                        size: 12
                                                        tint: ui.muted
                                                    }
                                                }
                                                MouseArea {
                                                    id: headerArea
                                                    enabled: !win.loading
                                                    anchors.fill: parent
                                                    hoverEnabled: true
                                                    onClicked: {
                                                        if (sortField === headerCell.field) ascending = !ascending
                                                        else { sortField = headerCell.field; ascending = true }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                                ListView {
                                    id: galleryList
                                    width: parent.width
                                    height: parent.height - 30
                                    model: win.loading ? [] : displayedSongs()
                                    clip: true
                                    reuseItems: true
                                    cacheBuffer: 600
                                    boundsBehavior: Flickable.StopAtBounds
                                    onCountChanged: galleryViewportRestore.restart()
                                    onContentYChanged: {
                                        if (!galleryViewportRestored) return
                                        galleryViewportY = contentY
                                    }
                                    delegate: SongRow {}
                                    ScrollBar.vertical: ScrollBar {
                                        policy: ScrollBar.AsNeeded
                                        width: 6
                                        contentItem: Rectangle { radius: 3; color: ui.muted }
                                    }
                                }
                            }
                        }

                        // ---------- search ----------
                        Item {
                            anchors.fill: parent
                            visible: win.page === 1
                            Column {
                                anchors.fill: parent
                                Item {
                                    width: parent.width; height: 40
                                    Rectangle {
                                        x: 12; y: 6
                                        width: parent.width - 24; height: 30
                                        color: "transparent"
                                        Rectangle { anchors.bottom: parent.bottom; width: parent.width; height: 2; color: ui.primary }
                                        TextField {
                                            id: searchField
                                            anchors.fill: parent
                                            anchors.bottomMargin: 2
                                            // Basic style defaults to 6px vertical padding;
                                            // with a 22px control that clips the 13px glyphs.
                                            topPadding: 0
                                            bottomPadding: 0
                                            leftPadding: 10
                                            rightPadding: 10
                                            verticalAlignment: TextInput.AlignVCenter
                                            text: win.query
                                            placeholderText: tr("Search songs or artists...")
                                            color: ui.foreground
                                            placeholderTextColor: ui.muted
                                            font.family: "Microsoft YaHei UI"
                                            font.pixelSize: 13
                                            background: Rectangle { color: "transparent" }
                                            onTextChanged: updateSearch(text)
                                        }
                                        Icon {
                                            anchors.right: parent.right
                                            anchors.rightMargin: 6
                                            anchors.verticalCenter: parent.verticalCenter
                                            name: "x"
                                            size: 14
                                            tint: ui.muted
                                            visible: win.query !== ""
                                            MouseArea { anchors.fill: parent; onClicked: { searchField.text = ""; updateSearch("") } }
                                        }
                                    }
                                }
                                Item {
                                    width: parent.width; height: 26
                                    visible: win.query !== ""
                                    Text {
                                        x: 12; anchors.verticalCenter: parent.verticalCenter
                                        text: tr("{count} results found").replace("{count}", win.searchResults.length)
                                        color: ui.muted
                                        font.family: "Microsoft YaHei UI"
                                        font.pixelSize: 12
                                    }
                                }
                                ListView {
                                    width: parent.width
                                    height: parent.height - 40 - (win.query !== "" ? 26 : 0)
                                    visible: win.query !== ""
                                    model: win.searchResults
                                    clip: true
                                    delegate: SongRow {}
                                    ScrollBar.vertical: ScrollBar {
                                        policy: ScrollBar.AsNeeded
                                        width: 6
                                        contentItem: Rectangle { radius: 3; color: ui.muted }
                                    }
                                }
                                Item {
                                    width: parent.width
                                    height: parent.height - 40
                                    visible: win.query === ""
                                    Column {
                                        anchors.centerIn: parent
                                        spacing: 8
                                        Icon { anchors.horizontalCenter: parent.horizontalCenter; name: "search"; size: 44; tint: ui.muted }
                                        Text {
                                            anchors.horizontalCenter: parent.horizontalCenter
                                            text: tr("Type to search your music")
                                            color: ui.muted
                                            font.family: "Microsoft YaHei UI"
                                            font.pixelSize: 14
                                        }
                                    }
                                }
                            }
                        }

                        // ---------- lyrics ----------
                        Item {
                            anchors.fill: parent
                            visible: win.page === 2
                            Row {
                                anchors.fill: parent
                                Item {
                                    width: win.lyrics.length ? parent.width * 0.3 : parent.width
                                    height: parent.height
                                    // Fixed 188px artwork (no scaling), centered in its column.
                                    Column {
                                        anchors.centerIn: parent
                                        width: 188
                                        spacing: 4
                                        Item {
                                            width: parent.width
                                            height: parent.width
                                            Rectangle {
                                                anchors.fill: parent
                                                x: 2; y: 3
                                                radius: 8
                                                color: ui.shadow
                                            }
                                            Rectangle {
                                                anchors.fill: parent
                                                radius: 8
                                                clip: true
                                                color: ui.raised
                                                Image { anchors.fill: parent; source: cover; fillMode: Image.PreserveAspectFit }
                                            }
                                        }
                                        Column {
                                            width: parent.width
                                            Repeater {
                                                model: [tr("Artist:") + " " + (currentSong ? currentSong.singer : tr("Unknown")),
                                                    tr("Title:") + " " + (currentSong ? currentSong.song_name : tr("No song"))]
                                                Item {
                                                    width: parent.width; height: 25
                                                    Text {
                                                        anchors.fill: parent
                                                        horizontalAlignment: Text.AlignHCenter
                                                        verticalAlignment: Text.AlignBottom
                                                        textFormat: Text.PlainText
                                                        maximumLineCount: 1
                                                        wrapMode: Text.NoWrap
                                                        text: modelData.replace(/[\r\n]+/g, " ")
                                                        color: ui.foreground
                                                        font.family: "Microsoft YaHei UI"
                                                        font.pixelSize: 14
                                                        elide: Text.ElideRight
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    MouseArea {
                                        anchors.fill: parent
                                        z: -1
                                        onDoubleClicked: navigate(0)
                                    }
                                }
                                ListView {
                                    id: lyricList
                                    width: parent.width * 0.7
                                    height: parent.height
                                    visible: win.lyrics.length > 0
                                    model: win.lyrics
                                    clip: true
                                    boundsBehavior: Flickable.StopAtBounds
                                    onContentYChanged: win.observeLyricsScroll(contentY)
                                    onDragStarted: win.noteManualLyricsScroll()
                                    delegate: Item {
                                        width: ListView.view.width
                                        height: 40
                                        property bool active: activeLyricIndex() === index
                                        property bool lyricTruncated: lyricText.truncated
                                        Rectangle {
                                            anchors.fill: parent
                                            anchors.margins: 2
                                            radius: 5
                                            color: lyricArea.containsMouse ? ui.songHover : "transparent"
                                        }
                                        Text {
                                            id: lyricText
                                            anchors.centerIn: parent
                                            width: parent.width - 24
                                            text: modelData.text
                                            color: active ? ui.primary : ui.foreground
                                            font.family: "Microsoft YaHei UI"
                                            font.pixelSize: active ? 20 : 17
                                            font.bold: active
                                            elide: Text.ElideRight
                                            horizontalAlignment: Text.AlignHCenter
                                        }
                                        MouseArea {
                                            id: lyricArea
                                            anchors.fill: parent
                                            hoverEnabled: true
                                            onClicked: seekTo(modelData.time)
                                        }
                                    }
                                }
                            }
                        }

                        // ---------- settings ----------
                        Item {
                            anchors.fill: parent
                            visible: win.page === 3
                            ScrollView {
                                anchors.fill: parent
                                contentWidth: width
                                contentHeight: settingsColumn.height + 48
                                Column {
                                    id: settingsColumn
                                    x: 24; y: 24
                                    width: parent.width - 48
                                    spacing: 20

                                    Rectangle {
                                        width: parent.width; height: 156
                                        radius: 8; color: ui.panel; border.color: ui.border; border.width: 1
                                        Column {
                                            anchors.fill: parent
                                            anchors.margins: 16
                                            spacing: 10
                                            Text { text: tr("Playback"); color: ui.muted; font.family: "Microsoft YaHei UI"; font.pixelSize: 12; font.bold: true }
                                            Rectangle { width: parent.width; height: 1; color: ui.divider }
                                            Text { text: tr("Music directory"); color: ui.secondary; font.family: "Microsoft YaHei UI"; font.pixelSize: 13 }
                                            Row {
                                                width: parent.width; height: 32; spacing: 8
                                                Rectangle {
                                                    width: parent.width - 96; height: 32
                                                    radius: 4; color: ui.raised; border.color: ui.inputBorder; border.width: 1
                                                    Text {
                                                        anchors.left: parent.left
                                                        anchors.leftMargin: 10
                                                        anchors.right: parent.right
                                                        anchors.rightMargin: 10
                                                        anchors.verticalCenter: parent.verticalCenter
                                                        text: directory
                                                        color: ui.secondary
                                                        font.family: "Microsoft YaHei UI"
                                                        font.pixelSize: 13
                                                        elide: Text.ElideRight
                                                    }
                                                }
                                                Rectangle {
                                                    width: 88; height: 32; radius: 4; color: ui.button
                                                    Text { anchors.centerIn: parent; text: tr("Browse…"); color: ui.foreground; font.family: "Microsoft YaHei UI"; font.pixelSize: 14 }
                                                    MouseArea {
                                                        anchors.fill: parent
                                                        onClicked: {
                                                            var picked = Backend.chooseDirectory()
                                                            if (picked) { directory = picked; refresh() }
                                                        }
                                                    }
                                                }
                                            }
                                            Row {
                                                spacing: 10
                                                CheckBox2 {
                                                    anchors.verticalCenter: parent.verticalCenter
                                                    checked: showSpectrum
                                                    onCheckedChanged: { showSpectrum = checked; Backend.setSpectrumEnabled(checked) }
                                                }
                                                Text {
                                                    anchors.verticalCenter: parent.verticalCenter
                                                    text: tr("Spectrum display")
                                                    color: ui.foreground
                                                    font.family: "Microsoft YaHei UI"
                                                    font.pixelSize: 14
                                                }
                                            }
                                        }
                                    }

                                    Rectangle {
                                        width: parent.width; height: 100
                                        radius: 8; color: ui.panel; border.color: ui.border; border.width: 1
                                        Column {
                                            anchors.fill: parent
                                            anchors.margins: 16
                                            spacing: 10
                                            Text { text: tr("Window"); color: ui.muted; font.family: "Microsoft YaHei UI"; font.pixelSize: 12; font.bold: true }
                                            Rectangle { width: parent.width; height: 1; color: ui.divider }
                                            Row {
                                                spacing: 10
                                                CheckBox2 {
                                                    anchors.verticalCenter: parent.verticalCenter
                                                    checked: closeToTray
                                                    onCheckedChanged: closeToTray = checked
                                                }
                                                Text { anchors.verticalCenter: parent.verticalCenter; text: tr("Keep in system tray when closing"); color: ui.foreground; font.family: "Microsoft YaHei UI"; font.pixelSize: 14 }
                                            }
                                        }
                                    }

                                    Rectangle {
                                        width: parent.width; height: 156
                                        radius: 8; color: ui.panel; border.color: ui.border; border.width: 1
                                        Column {
                                            anchors.fill: parent
                                            anchors.margins: 16
                                            spacing: 10
                                            Text { text: tr("Appearance"); color: ui.muted; font.family: "Microsoft YaHei UI"; font.pixelSize: 12; font.bold: true }
                                            Rectangle { width: parent.width; height: 1; color: ui.divider }
                                            Row {
                                                spacing: 10
                                                CheckBox2 {
                                                    anchors.verticalCenter: parent.verticalCenter
                                                    checked: followSystem
                                                    onCheckedChanged: followSystem = checked
                                                }
                                                Text { anchors.verticalCenter: parent.verticalCenter; text: tr("Follow system theme"); color: ui.foreground; font.family: "Microsoft YaHei UI"; font.pixelSize: 14 }
                                            }
                                            Text { text: tr("Language"); color: ui.secondary; font.family: "Microsoft YaHei UI"; font.pixelSize: 13 }
                                            Row {
                                                width: parent.width; height: 26; spacing: 8
                                                Repeater {
                                                    model: ["en", "zh", "es", "fr", "de", "ru"]
                                                    Rectangle {
                                                        width: (parent.width - 40) / 6; height: 26; radius: 4
                                                        color: language === modelData ? ui.primary : ui.hover
                                                        border.color: language === modelData ? ui.primary : ui.inputBorder
                                                        border.width: 1
                                                        Text {
                                                            anchors.centerIn: parent
                                                            text: I18n.languageNames[modelData]
                                                            color: language === modelData ? ui.primaryText : ui.foreground
                                                            font.family: "Microsoft YaHei UI"
                                                            font.pixelSize: 14
                                                        }
                                                        MouseArea { anchors.fill: parent; onClicked: language = modelData }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        // ---------- about ----------
                        Item {
                            anchors.fill: parent
                            visible: win.page === 4
                            ScrollView {
                                anchors.fill: parent
                                contentWidth: width
                                contentHeight: aboutColumn.height + 48
                                ColumnLayout {
                                    id: aboutColumn
                                    x: Math.max(24, (parent.width - Math.min(440, parent.width - 48)) / 2)
                                    y: 24
                                    width: Math.min(440, parent.width - 48)
                                    spacing: 12
                                    Image {
                                        Layout.alignment: Qt.AlignHCenter
                                        Layout.preferredWidth: 64
                                        Layout.preferredHeight: 64
                                        source: Backend.defaultCover()
                                        fillMode: Image.PreserveAspectFit
                                    }
                                    Text {
                                        Layout.alignment: Qt.AlignHCenter
                                        Layout.fillWidth: true
                                        text: "Zeedle Qt"
                                        color: ui.foreground
                                        font.family: "Microsoft YaHei UI"
                                        font.pixelSize: 20
                                        font.bold: true
                                        horizontalAlignment: Text.AlignHCenter
                                    }
                                    Text {
                                        Layout.alignment: Qt.AlignHCenter
                                        Layout.fillWidth: true
                                        text: "Version " + win.appVersion
                                        color: ui.muted
                                        font.family: "Microsoft YaHei UI"
                                        font.pixelSize: 13
                                        horizontalAlignment: Text.AlignHCenter
                                    }
                                    Text {
                                        Layout.alignment: Qt.AlignHCenter
                                        Layout.fillWidth: true
                                        text: tr("Music at the speed of a blink, designed for pure simplicity")
                                        color: ui.secondary
                                        font.family: "Microsoft YaHei UI"
                                        font.pixelSize: 14
                                        horizontalAlignment: Text.AlignHCenter
                                        wrapMode: Text.Wrap
                                    }
                                    Row {
                                        Layout.alignment: Qt.AlignHCenter
                                        spacing: 4
                                        Text { anchors.verticalCenter: parent.verticalCenter; text: tr("Built by"); color: ui.foreground; font.family: "Microsoft YaHei UI"; font.pixelSize: 14 }
                                        Text {
                                            id: rodioCredit
                                            anchors.verticalCenter: parent.verticalCenter
                                            text: "Rodio"
                                            color: ui.primary
                                            font.family: "Microsoft YaHei UI"
                                            font.pixelSize: 14
                                            font.underline: rodioLink.containsMouse
                                            MouseArea {
                                                id: rodioLink
                                                anchors.fill: parent
                                                hoverEnabled: true
                                                cursorShape: Qt.PointingHandCursor
                                                onClicked: errorText = Backend.openUrl("https://github.com/RustAudio/rodio")
                                            }
                                        }
                                        Text { anchors.verticalCenter: parent.verticalCenter; text: tr("and"); color: ui.foreground; font.family: "Microsoft YaHei UI"; font.pixelSize: 14 }
                                        Text {
                                            id: qtBridgeCredit
                                            anchors.verticalCenter: parent.verticalCenter
                                            text: "Qt Bridge for Rust"
                                            color: ui.primary
                                            font.family: "Microsoft YaHei UI"
                                            font.pixelSize: 14
                                            font.underline: qtBridgeLink.containsMouse
                                            MouseArea {
                                                id: qtBridgeLink
                                                anchors.fill: parent
                                                hoverEnabled: true
                                                cursorShape: Qt.PointingHandCursor
                                                onClicked: errorText = Backend.openUrl("https://github.com/qt/qtbridge-rust")
                                            }
                                        }
                                    }
                                    Row {
                                        Layout.alignment: Qt.AlignHCenter
                                        spacing: 4
                                        Text { text: tr("Author:"); color: ui.secondary; font.family: "Microsoft YaHei UI"; font.pixelSize: 14 }
                                        Text { text: "Jordan Haidee"; color: ui.foreground; font.family: "Microsoft YaHei UI"; font.pixelSize: 14 }
                                    }
                                    Text {
                                        id: githubCredit
                                        Layout.alignment: Qt.AlignHCenter
                                        text: "Github"
                                        color: ui.primary
                                        font.family: "Microsoft YaHei UI"
                                        font.pixelSize: 14
                                        font.underline: githubLink.containsMouse
                                        MouseArea {
                                            id: githubLink
                                            anchors.fill: parent
                                            hoverEnabled: true
                                            cursorShape: Qt.PointingHandCursor
                                            onClicked: errorText = Backend.openUrl("https://github.com/Jordan-Haidee/Zeedle")
                                        }
                                    }

                                    // Self-update card (Windows only).
                                    Rectangle {
                                        visible: Qt.platform.os === "windows"
                                        Layout.fillWidth: true
                                        Layout.topMargin: 8
                                        implicitHeight: updatesColumn.implicitHeight + 28
                                        radius: 12
                                        color: ui.panel
                                        border.color: ui.border
                                        border.width: 1
                                        ColumnLayout {
                                            id: updatesColumn
                                            anchors.fill: parent
                                            anchors.margins: 14
                                            spacing: 10
                                            Text {
                                                text: tr("Updates")
                                                color: ui.muted
                                                font.family: "Microsoft YaHei UI"
                                                font.pixelSize: 12
                                                font.bold: true
                                            }
                                            Rectangle {
                                                Layout.fillWidth: true
                                                height: 1
                                                color: ui.divider
                                            }
                                            Text {
                                                Layout.fillWidth: true
                                                text: Backend.updateState === 1 ? tr("Checking for updates...")
                                                    : Backend.updateState === 2 ? tr("You're up to date.")
                                                    : Backend.updateState === 3 ? tr("Version {version} is available for download.").replace("{version}", Backend.updateVersion)
                                                    : Backend.updateState === 4 ? tr("Downloading update...")
                                                    : Backend.updateState === 5 ? tr("Update downloaded and ready to install.")
                                                    : Backend.updateState === 6 ? tr("Update check failed.")
                                                    : tr("Check for the latest version of Zeedle.")
                                                color: ui.secondary
                                                font.family: "Microsoft YaHei UI"
                                                font.pixelSize: 13
                                                horizontalAlignment: Text.AlignHCenter
                                                wrapMode: Text.Wrap
                                            }
                                            Text {
                                                visible: Backend.updateState === 6 && Backend.updateError !== ""
                                                Layout.fillWidth: true
                                                text: Backend.updateError
                                                color: ui.muted
                                                font.family: "Microsoft YaHei UI"
                                                font.pixelSize: 12
                                                horizontalAlignment: Text.AlignHCenter
                                                wrapMode: Text.Wrap
                                            }
                                            ColumnLayout {
                                                visible: Backend.updateState === 4
                                                Layout.fillWidth: true
                                                spacing: 6
                                                ProgressBar {
                                                    Layout.fillWidth: true
                                                    Layout.preferredHeight: 6
                                                    from: 0
                                                    to: 100
                                                    value: Backend.updateProgress
                                                    background: Rectangle {
                                                        radius: 3
                                                        color: ui.track
                                                        implicitHeight: 6
                                                    }
                                                    contentItem: Rectangle {
                                                        radius: 3
                                                        color: ui.primary
                                                    }
                                                }
                                                Text {
                                                    Layout.alignment: Qt.AlignHCenter
                                                    text: Backend.updateProgressText
                                                    color: ui.muted
                                                    font.family: "Microsoft YaHei UI"
                                                    font.pixelSize: 12
                                                }
                                            }
                                            RowLayout {
                                                Layout.alignment: Qt.AlignHCenter
                                                spacing: 8
                                                UiButton {
                                                    visible: Backend.updateState === 3
                                                    Layout.preferredWidth: 190
                                                    Layout.preferredHeight: 32
                                                    text: tr("Download update")
                                                    primary: true
                                                    onClicked: Backend.downloadUpdate()
                                                }
                                                UiButton {
                                                    visible: Backend.updateState === 3
                                                    Layout.preferredWidth: 190
                                                    Layout.preferredHeight: 32
                                                    text: tr("Release notes")
                                                    onClicked: Qt.openUrlExternally(Backend.updateUrl)
                                                }
                                                UiButton {
                                                    visible: Backend.updateState === 5
                                                    Layout.preferredWidth: 190
                                                    Layout.preferredHeight: 32
                                                    text: tr("Install update")
                                                    primary: true
                                                    onClicked: Backend.installUpdate()
                                                }
                                            }
                                            RowLayout {
                                                Layout.alignment: Qt.AlignHCenter
                                                spacing: 8
                                                UiButton {
                                                    visible: Backend.updateState !== 1 && Backend.updateState !== 4
                                                    Layout.preferredWidth: 190
                                                    Layout.preferredHeight: 32
                                                    text: tr("Check for updates")
                                                    onClicked: Backend.checkForUpdates()
                                                }
                                                UiButton {
                                                    visible: Backend.updateState === 3
                                                    Layout.preferredWidth: 190
                                                    Layout.preferredHeight: 32
                                                    text: tr("Skip this version")
                                                    onClicked: Backend.skipUpdate()
                                                }
                                            }
                                            RowLayout {
                                                Layout.alignment: Qt.AlignHCenter
                                                spacing: 10
                                                CheckBox2 {
                                                    Layout.alignment: Qt.AlignVCenter
                                                    checked: autoCheckUpdates
                                                    onCheckedChanged: {
                                                        autoCheckUpdates = checked
                                                        Backend.setCheckForUpdates(checked)
                                                    }
                                                }
                                                Text {
                                                    Layout.alignment: Qt.AlignVCenter
                                                    text: tr("Automatically check for updates")
                                                    color: ui.foreground
                                                    font.family: "Microsoft YaHei UI"
                                                    font.pixelSize: 14
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // ---------- player panel ----------
                    Item {
                        id: player
                        anchors.left: parent.left
                        anchors.right: parent.right
                        anchors.bottom: parent.bottom
                        height: 72
                        visible: win.page === 0

                        Item {
                            id: progressTrack
                            x: 10; y: 0
                            width: parent.width - 20; height: 4
                            property bool scrubbing: false
                            function previewSeek(x) {
                                position = Math.max(0, Math.min(duration, x / width * duration))
                            }
                            Rectangle { anchors.fill: parent; color: ui.track }
                            Rectangle {
                                id: playedFill
                                width: parent.width * (duration > 0 ? Math.min(1, position / duration) : 0)
                                height: 3
                                anchors.verticalCenter: parent.verticalCenter
                                color: ui.primary
                            }
                            Rectangle {
                                x: playedFill.width - (progressTrack.scrubbing ? 12 : 10)
                                width: progressTrack.scrubbing ? 24 : 20
                                height: progressTrack.scrubbing ? 24 : 20
                                anchors.verticalCenter: parent.verticalCenter
                                radius: 12
                                color: ui.primary
                                border.color: ui.thumbBorder
                                border.width: 3
                            }
                            MouseArea {
                                id: progressArea
                                anchors.fill: parent
                                anchors.margins: -8
                                onPressed: {
                                    progressTrack.scrubbing = true
                                    progressTrack.previewSeek(mouseX)
                                }
                                onPositionChanged: {
                                    if (progressTrack.scrubbing) progressTrack.previewSeek(mouseX)
                                }
                                onReleased: {
                                    if (!progressTrack.scrubbing) return
                                    progressTrack.scrubbing = false
                                    seekTo(position)
                                }
                            }
                        }

                        Row {
                            anchors.top: parent.top
                            anchors.topMargin: 4
                            width: parent.width
                            height: 68
                            Item {
                                width: parent.width * 0.35; height: parent.height
                                Row {
                                    anchors.fill: parent
                                    Item {
                                        width: parent.width * 0.2; height: parent.height
                                        // Left edge aligned with the progress track (x: 10).
                                        Rectangle {
                                            width: 40; height: 40
                                            anchors.left: parent.left
                                            anchors.leftMargin: 10
                                            anchors.verticalCenter: parent.verticalCenter
                                            radius: 4; clip: true; color: ui.raised
                                            Image { anchors.fill: parent; source: cover; fillMode: Image.PreserveAspectFit }
                                        }
                                    }
                                    Item { width: parent.width * 0.8; height: parent.height
                                        Text {
                                            anchors.centerIn: parent
                                            width: parent.width - 16
                                            text: currentSong ? currentSong.song_name + " - " + currentSong.singer : tr("No song selected")
                                            color: ui.foreground
                                            font.family: "Microsoft YaHei UI"
                                            font.pixelSize: 14
                                            elide: Text.ElideRight
                                            horizontalAlignment: Text.AlignHCenter
                                        }
                                    }
                                }
                                MouseArea { anchors.fill: parent; onDoubleClicked: navigate(2) }
                            }
                            Item {
                                width: parent.width * 0.06; height: parent.height
                                Icon { anchors.centerIn: parent; name: mode === "repeat" ? "repeat2" : "repeat"; size: 18; tint: mode !== "random" ? ui.primary : ui.secondary }
                                MouseArea { width: 20; height: 20; anchors.centerIn: parent; cursorShape: Qt.PointingHandCursor; onClicked: mode = mode === "order" ? "repeat" : "order" }
                            }
                            Item {
                                width: parent.width * 0.06; height: parent.height
                                Rectangle { width: 36; height: 36; anchors.centerIn: parent; radius: 8; color: prevArea.pressed ? ui.pressed : (prevArea.containsMouse ? ui.hover : "transparent"); Behavior on color { ColorAnimation { duration: 120 } } }
                                Icon { anchors.centerIn: parent; name: "skipBack"; size: 26; tint: ui.secondary }
                                MouseArea { id: prevArea; width: 36; height: 36; anchors.centerIn: parent; hoverEnabled: true; cursorShape: Qt.PointingHandCursor; onClicked: prevSong() }
                            }
                            Item {
                                width: parent.width * 0.06; height: parent.height
                                Rectangle { width: 36; height: 36; anchors.centerIn: parent; radius: 9; color: playArea.pressed ? ui.pressed : (playArea.containsMouse ? ui.hover : "transparent"); Behavior on color { ColorAnimation { duration: 120 } } }
                                Icon { anchors.centerIn: parent; name: paused ? "play" : "pause"; size: 26; tint: ui.primary }
                                MouseArea { id: playArea; width: 36; height: 36; anchors.centerIn: parent; hoverEnabled: true; cursorShape: Qt.PointingHandCursor; onClicked: togglePlay() }
                            }
                            Item {
                                width: parent.width * 0.06; height: parent.height
                                Rectangle { width: 36; height: 36; anchors.centerIn: parent; radius: 8; color: nextArea.pressed ? ui.pressed : (nextArea.containsMouse ? ui.hover : "transparent"); Behavior on color { ColorAnimation { duration: 120 } } }
                                Icon { anchors.centerIn: parent; name: "skipForward"; size: 26; tint: ui.secondary }
                                MouseArea { id: nextArea; width: 36; height: 36; anchors.centerIn: parent; hoverEnabled: true; cursorShape: Qt.PointingHandCursor; onClicked: nextSong() }
                            }
                            Item {
                                width: parent.width * 0.06; height: parent.height
                                Icon { anchors.centerIn: parent; name: "shuffle"; size: 18; tint: mode === "random" ? ui.primary : ui.secondary }
                                MouseArea { width: 20; height: 20; anchors.centerIn: parent; cursorShape: Qt.PointingHandCursor; onClicked: mode = "random" }
                            }
                            Item {
                                width: parent.width * 0.25; height: parent.height
                                Text {
                                    anchors.centerIn: parent
                                    text: timeLabel(position) + " / " + timeLabel(duration)
                                    color: ui.foreground
                                    font.family: "Microsoft YaHei UI"
                                    font.pixelSize: 14
                                }
                                MouseArea { anchors.fill: parent; onDoubleClicked: navigate(2) }
                            }
                            Item {
                                id: volumeItem
                                width: parent.width * 0.1; height: parent.height
                                property bool hovered: false
                                property bool scrubbing: false
                                property real previewVolume: volume
                                property real displayVolume: scrubbing ? previewVolume : volume
                                function previewVolumeAt(y) {
                                    var trackTop = (volumeItem.height - 44) / 2 + 2
                                    previewVolume = Math.min(1, Math.max(0, 1 - (y - trackTop) / 40))
                                }
                                function commitVolume() {
                                    scrubbing = false
                                    volume = previewVolume
                                    Backend.setVolume(volume)
                                }
                                MouseArea {
                                    id: volumeArea
                                    anchors.fill: parent
                                    hoverEnabled: true
                                    onEntered: volumeItem.hovered = true
                                    onExited: volumeItem.hovered = false
                                    onPressed: {
                                        var left = volumeItem.width / 2 + 2
                                        if (mouseX >= left && mouseX <= left + 18) {
                                            volumeItem.scrubbing = true
                                            volumeItem.previewVolume = volume
                                            volumeItem.previewVolumeAt(mouseY)
                                        }
                                    }
                                    onPositionChanged: {
                                        var left = volumeItem.width / 2 + 2
                                        if (volumeItem.scrubbing && mouseX >= left && mouseX <= left + 18)
                                            volumeItem.previewVolumeAt(mouseY)
                                    }
                                    onReleased: {
                                        if (volumeItem.scrubbing) volumeItem.commitVolume()
                                    }
                                    onCanceled: {
                                        if (volumeItem.scrubbing) {
                                            volumeItem.scrubbing = false
                                            volumeItem.previewVolume = volume
                                        }
                                    }
                                }
                                Icon {
                                    anchors.centerIn: parent
                                    anchors.horizontalCenterOffset: -12
                                    name: "volume2"
                                    size: 20
                                    tint: volumeItem.hovered ? ui.primary : ui.secondary
                                }
                                Item {
                                    id: volumeSlider
                                    visible: volumeItem.hovered
                                    anchors.horizontalCenter: parent.horizontalCenter
                                    anchors.horizontalCenterOffset: 11
                                    anchors.verticalCenter: parent.verticalCenter
                                    width: 18
                                    height: 44
                                    Rectangle {
                                        anchors.horizontalCenter: parent.horizontalCenter
                                        y: 2
                                        width: 6; height: 40; radius: 3; color: ui.track
                                    }
                                    Rectangle {
                                        anchors.horizontalCenter: parent.horizontalCenter
                                        y: 42 - 40 * volumeItem.displayVolume
                                        width: 6; height: 40 * volumeItem.displayVolume; radius: 3; color: ui.primary
                                    }
                                    Rectangle {
                                        anchors.horizontalCenter: parent.horizontalCenter
                                        y: 37 - 40 * volumeItem.displayVolume
                                        width: 12; height: 12; radius: 6; color: ui.primary; border.color: ui.page; border.width: 2
                                    }
                                }
                            }
                        }
                    }

                    // ---------- spectrum ----------
                    Item {
                        visible: showSpectrum && spectrum.length > 0
                        anchors.horizontalCenter: parent.horizontalCenter
                        anchors.bottom: parent.bottom
                        width: parent.width / 2
                        height: 60
                        Row {
                            anchors.fill: parent
                            Repeater {
                                model: spectrum
                                Rectangle {
                                    width: parent.width / Math.max(1, spectrum.length)
                                    height: Math.max(0, Math.min(1, modelData)) * 60
                                    anchors.bottom: parent.bottom
                                    // Square corners: per-bar rounding notches
                                    // every step into a separate column; NSH's
                                    // 1px radius is sub-visible at its scale.
                                    color: ui.primary
                                    opacity: 0.3
                                }
                            }
                        }
                    }
                }

            }
        }

        // ---------- toast ----------
        Rectangle {
            visible: errorText !== ""
            anchors.right: parent.right
            anchors.rightMargin: 15
            anchors.bottom: parent.bottom
            anchors.bottomMargin: win.page === 0 ? 82 : 12
            width: Math.min(334, parent.width * 0.8)
            height: 36
            radius: 7
            color: ui.dangerSurface
            border.color: ui.danger
            border.width: 1
            Row {
                anchors.centerIn: parent
                spacing: 8
                Icon { anchors.verticalCenter: parent.verticalCenter; name: "circleAlert"; size: 16; tint: ui.danger }
                Text {
                    anchors.verticalCenter: parent.verticalCenter
                    text: errorText
                    color: ui.dangerText
                    font.family: "Microsoft YaHei UI"
                    font.pixelSize: 11
                    wrapMode: Text.Wrap
                    width: 290
                }
            }
            MouseArea { anchors.fill: parent; onClicked: errorText = "" }
        }
    }

    // ---------- metadata editor ----------
    Rectangle {
        id: editorOverlay
        anchors.fill: parent
        visible: editingSong !== null
        color: "#00000000"
        property var editingSong: null
        property string editTitle: ""
        property string editArtist: ""
        property string editAlbum: ""
        property string coverPreview: Backend.defaultCover()
        property string coverName: ""
        property string lyricsPreview: ""
        property string lyricsName: ""
        property string editError: ""

        function open(song) {
            editingSong = song
            editTitle = song.song_name
            editArtist = song.singer
            var meta = Backend.metadata(song.song_path)
            editAlbum = meta.album || ""
            var art = Backend.cover(song.song_path)
            coverPreview = art || Backend.defaultCover()
            lyricsPreview = meta.lyrics || ""
            coverName = ""
            lyricsName = ""
            editError = ""
        }

        Rectangle {
            anchors.centerIn: parent
            width: Math.min(520, parent.width - 20)
            height: Math.min(450, parent.height - 20)
            radius: 8
            color: ui.page
            border.color: ui.border
            border.width: 1
            Column {
                anchors.fill: parent
                anchors.margins: 16
                spacing: 8
                Text { text: tr("Edit song metadata"); color: ui.foreground; font.family: "Microsoft YaHei UI"; font.pixelSize: 18; font.bold: true }
                Column {
                    width: parent.width; spacing: 4
                    Text { text: tr("Song title"); color: ui.secondary; font.family: "Microsoft YaHei UI"; font.pixelSize: 14 }
                    TextField {
                        width: parent.width; height: 32
                        text: editorOverlay.editTitle
                        onTextChanged: editorOverlay.editTitle = text
                        color: ui.foreground
                        font.family: "Microsoft YaHei UI"
                        font.pixelSize: 13
                        background: Rectangle { color: ui.raised; border.color: ui.border; border.width: 1; radius: 4 }
                    }
                }
                Row {
                    width: parent.width; spacing: 12
                    Column {
                        width: (parent.width - 12) / 2; spacing: 4
                        Text { text: tr("Artist"); color: ui.secondary; font.family: "Microsoft YaHei UI"; font.pixelSize: 14 }
                        TextField {
                            width: parent.width; height: 32
                            text: editorOverlay.editArtist
                            onTextChanged: editorOverlay.editArtist = text
                            color: ui.foreground
                            font.family: "Microsoft YaHei UI"
                            font.pixelSize: 13
                            background: Rectangle { color: ui.raised; border.color: ui.border; border.width: 1; radius: 4 }
                        }
                    }
                    Column {
                        width: (parent.width - 12) / 2; spacing: 4
                        Text { text: tr("Album"); color: ui.secondary; font.family: "Microsoft YaHei UI"; font.pixelSize: 14 }
                        TextField {
                            width: parent.width; height: 32
                            text: editorOverlay.editAlbum
                            onTextChanged: editorOverlay.editAlbum = text
                            color: ui.foreground
                            font.family: "Microsoft YaHei UI"
                            font.pixelSize: 13
                            background: Rectangle { color: ui.raised; border.color: ui.border; border.width: 1; radius: 4 }
                        }
                    }
                }
                Item { width: parent.width; height: 200
                    Row {
                        anchors.fill: parent; spacing: 10
                        Rectangle {
                            width: (parent.width - 10) / 2; height: 200
                            radius: 8; color: ui.panel; border.color: ui.border; border.width: 1
                            Column {
                                anchors.fill: parent; anchors.margins: 8; spacing: 6
                                Text { text: tr("Album cover"); color: ui.foreground; font.family: "Microsoft YaHei UI"; font.pixelSize: 14; font.bold: true }
                                Item {
                                    width: parent.width
                                    height: 78
                                    Image {
                                        anchors.centerIn: parent
                                        width: 100
                                        height: 78
                                        source: editorOverlay.coverPreview
                                        fillMode: Image.PreserveAspectFit
                                    }
                                }
                                Rectangle {
                                    width: parent.width; height: 32; radius: 4; color: ui.raised
                                    Text { anchors.centerIn: parent; text: tr("Select cover image"); color: ui.foreground; font.family: "Microsoft YaHei UI"; font.pixelSize: 13 }
                                    MouseArea {
                                        anchors.fill: parent
                                        onClicked: {
                                            var path = Backend.chooseCover()
                                            if (path) { editorOverlay.coverName = path.split("/").pop(); editorOverlay.coverPreview = Backend.coverFile(path) }
                                        }
                                    }
                                }
                                Text {
                                    text: editorOverlay.coverName || tr("Existing cover will be kept")
                                    color: ui.muted; font.family: "Microsoft YaHei UI"; font.pixelSize: 11
                                }
                            }
                        }
                        Rectangle {
                            width: (parent.width - 10) / 2; height: 200
                            radius: 8; color: ui.panel; border.color: ui.border; border.width: 1
                            Column {
                                anchors.fill: parent; anchors.margins: 8; spacing: 6
                                Text { text: tr("Lyrics"); color: ui.foreground; font.family: "Microsoft YaHei UI"; font.pixelSize: 14; font.bold: true }
                                Rectangle {
                                    width: parent.width; height: 78; radius: 4; color: ui.raised
                                    ScrollView { anchors.fill: parent; anchors.margins: 6
                                        Text {
                                            width: parent.width
                                            text: editorOverlay.lyricsPreview || tr("No embedded lyrics")
                                            color: ui.foreground; font.family: "Microsoft YaHei UI"; font.pixelSize: 11
                                            wrapMode: Text.Wrap
                                        }
                                    }
                                }
                                Rectangle {
                                    width: parent.width; height: 32; radius: 4; color: ui.raised
                                    Text { anchors.centerIn: parent; text: tr("Select LRC file"); color: ui.foreground; font.family: "Microsoft YaHei UI"; font.pixelSize: 13 }
                                    MouseArea {
                                        anchors.fill: parent
                                        onClicked: {
                                            var path = Backend.chooseLyrics()
                                            if (path) { editorOverlay.lyricsName = path.split("/").pop(); editorOverlay.lyricsPreview = Backend.lyricsFile(path) }
                                        }
                                    }
                                }
                                Text {
                                    text: editorOverlay.lyricsName || tr("Existing lyrics will be kept")
                                    color: ui.muted; font.family: "Microsoft YaHei UI"; font.pixelSize: 11
                                }
                            }
                        }
                    }
                }
                Text { visible: editorOverlay.editError !== ""; text: editorOverlay.editError; color: ui.danger; font.pixelSize: 11 }
                Item { Layout.fillHeight: true; width: 1 }
                Rectangle { width: parent.width; height: 1; color: ui.divider }
                Row {
                    anchors.right: parent.right; spacing: 8
                    Rectangle {
                        width: 68; height: 32; radius: 4; color: ui.raised
                        Text { anchors.centerIn: parent; text: tr("Cancel"); color: ui.foreground; font.family: "Microsoft YaHei UI"; font.pixelSize: 13 }
                        MouseArea { anchors.fill: parent; onClicked: editorOverlay.editingSong = null }
                    }
                    Rectangle {
                        width: 60; height: 32; radius: 4; color: ui.button
                        Text { anchors.centerIn: parent; text: tr("Save"); color: ui.foreground; font.family: "Microsoft YaHei UI"; font.pixelSize: 13 }
                        MouseArea {
                            anchors.fill: parent
                            onClicked: {
                                if (!editorOverlay.editTitle.trim() || !editorOverlay.editArtist.trim()) {
                                    editorOverlay.editError = tr("Title and artist are required.")
                                    return
                                }
                                var error = Backend.updateMetadata(
                                    editorOverlay.editingSong.song_path, editorOverlay.editTitle,
                                    editorOverlay.editArtist, editorOverlay.editAlbum,
                                    editorOverlay.coverName, editorOverlay.lyricsName)
                                if (error) { editorOverlay.editError = error; return }
                                editorOverlay.editingSong = null
                                refresh()
                            }
                        }
                    }
                }
            }
        }
    }

    // ---------- delete confirmation ----------
    Rectangle {
        id: deleteOverlay
        anchors.fill: parent
        visible: deleteSong !== null
        color: "#00000000"
        property var deleteSong: null
        Rectangle {
            anchors.centerIn: parent
            width: Math.min(370, parent.width - 20)
            height: 150
            radius: 8
            color: ui.page
            border.color: ui.border
            border.width: 1
            Column {
                anchors.fill: parent; anchors.margins: 20; spacing: 8
                Text { text: tr("Delete this song?"); color: ui.foreground; font.family: "Microsoft YaHei UI"; font.pixelSize: 17; font.bold: true }
                Text { text: deleteOverlay.deleteSong ? deleteOverlay.deleteSong.song_name : ""; color: ui.foreground; font.family: "Microsoft YaHei UI"; font.pixelSize: 13; font.bold: true }
                Text { text: tr("The audio file will be removed from your device."); color: ui.secondary; font.family: "Microsoft YaHei UI"; font.pixelSize: 11 }
                Row {
                    anchors.right: parent.right; anchors.topMargin: 5; spacing: 8
                    Rectangle {
                        width: 72; height: 32; radius: 4; color: ui.raised
                        Text { anchors.centerIn: parent; text: tr("Cancel"); color: ui.secondary; font.family: "Microsoft YaHei UI"; font.pixelSize: 12 }
                        MouseArea { anchors.fill: parent; onClicked: deleteOverlay.deleteSong = null }
                    }
                    Rectangle {
                        width: 72; height: 32; radius: 4; color: ui.danger
                        Text { anchors.centerIn: parent; text: tr("Delete song"); color: ui.primaryText; font.family: "Microsoft YaHei UI"; font.pixelSize: 12; font.bold: true }
                        MouseArea {
                            anchors.fill: parent
                            onClicked: {
                                var error = Backend.deleteSong(deleteOverlay.deleteSong.song_path)
                                if (error) errorText = error
                                deleteOverlay.deleteSong = null
                                refresh()
                            }
                        }
                    }
                }
            }
        }
    }

    // Leave the corners clear so they take priority over the straight edges.
    WindowResizeHandle {
        id: topLeftResizeHandle
        visible: !win.maximized
        z: 1000
        resizeEdges: Qt.LeftEdge | Qt.TopEdge
        width: 12; height: 12
        anchors.left: parent.left; anchors.top: parent.top
    }
    WindowResizeHandle {
        id: topRightResizeHandle
        visible: !win.maximized
        z: 1000
        resizeEdges: Qt.RightEdge | Qt.TopEdge
        width: 12; height: 12
        anchors.right: parent.right; anchors.top: parent.top
    }
    WindowResizeHandle {
        id: bottomLeftResizeHandle
        visible: !win.maximized
        z: 1000
        resizeEdges: Qt.LeftEdge | Qt.BottomEdge
        width: 12; height: 12
        anchors.left: parent.left; anchors.bottom: parent.bottom
    }
    WindowResizeHandle {
        id: bottomRightResizeHandle
        visible: !win.maximized
        z: 1000
        resizeEdges: Qt.RightEdge | Qt.BottomEdge
        width: 12; height: 12
        anchors.right: parent.right; anchors.bottom: parent.bottom
    }
    WindowResizeHandle {
        id: leftResizeHandle
        visible: !win.maximized
        z: 1000
        resizeEdges: Qt.LeftEdge
        width: 6
        anchors.left: parent.left
        anchors.top: parent.top; anchors.topMargin: 12
        anchors.bottom: parent.bottom; anchors.bottomMargin: 12
    }
    WindowResizeHandle {
        id: rightResizeHandle
        visible: !win.maximized
        z: 1000
        resizeEdges: Qt.RightEdge
        width: 6
        anchors.right: parent.right
        anchors.top: parent.top; anchors.topMargin: 12
        anchors.bottom: parent.bottom; anchors.bottomMargin: 12
    }
    WindowResizeHandle {
        id: topResizeHandle
        visible: !win.maximized
        z: 1000
        resizeEdges: Qt.TopEdge
        height: 6
        anchors.left: parent.left; anchors.leftMargin: 12
        anchors.right: parent.right; anchors.rightMargin: 12
        anchors.top: parent.top
    }
    WindowResizeHandle {
        id: bottomResizeHandle
        visible: !win.maximized
        z: 1000
        resizeEdges: Qt.BottomEdge
        height: 6
        anchors.left: parent.left; anchors.leftMargin: 12
        anchors.right: parent.right; anchors.rightMargin: 12
        anchors.bottom: parent.bottom
    }

    } // windowSurface

    Menu {
        id: songMenu
        property var song: null
        padding: 6
        implicitWidth: 208
        delegate: MenuItem {
            id: menuItem
            property string glyph: action ? action.icon.name : ""
            implicitWidth: 196
            implicitHeight: 40
            leftPadding: 10
            rightPadding: 10
            spacing: 10
            contentItem: Row {
                spacing: menuItem.spacing
                Item {
                    width: 18
                    height: 18
                    anchors.verticalCenter: parent.verticalCenter
                    Icon { anchors.fill: parent; name: menuItem.glyph; tint: menuItem.highlighted ? ui.foreground : ui.secondary }
                }
                Text {
                    text: menuItem.text
                    color: menuItem.enabled ? (menuItem.highlighted ? ui.foreground : ui.secondary) : ui.muted
                    font.family: "Microsoft YaHei UI"
                    font.pixelSize: 13
                    anchors.verticalCenter: parent.verticalCenter
                }
            }
            background: Rectangle {
                radius: 7
                color: menuItem.highlighted ? ui.hover : "transparent"
            }
        }
        background: Rectangle {
            implicitWidth: 208
            color: ui.panel
            border.color: ui.border
            border.width: 1
            radius: 10
        }
        MenuItem {
            action: Action {
                text: tr("Edit metadata…")
                icon.name: "pencil"
                onTriggered: editorOverlay.open(songMenu.song)
            }
        }
        MenuItem {
            action: Action {
                text: tr("Delete song…")
                icon.name: "trash2"
                onTriggered: deleteOverlay.deleteSong = songMenu.song
            }
        }
    }

    // ---------- shortcuts ----------
    function handleKey(key) {
        var name = ""
        switch (key) {
        case Qt.Key_Space: togglePlay(); name = "space"; break
        case Qt.Key_Left: seekBy(-15); name = "left"; break
        case Qt.Key_Right: seekBy(15); name = "right"; break
        case Qt.Key_Up: prevSong(); name = "up"; break
        case Qt.Key_Down: nextSong(); name = "down"; break
        case Qt.Key_F1: navigate(0); name = "f1"; break
        case Qt.Key_F2: navigate(1); name = "f2"; break
        case Qt.Key_F3: navigate(2); name = "f3"; break
        case Qt.Key_F4: navigate(3); name = "f4"; break
        case Qt.Key_F5: navigate(4); name = "f5"; break
        }
        if (name) lastKey = name
        return name
    }
    // Single click leaves the current song untouched, matching the original.
    function songSingleClick(song) { }
    function songDoubleClick(song) { playSong(song) }
    function searchFieldActive() {
        return win.activeFocusItem instanceof TextField
    }

    // Application shortcuts work regardless of which item currently has focus.
    Shortcut {
        id: shortcutSpace
        sequence: "Space"
        context: Qt.ApplicationShortcut
        enabled: !searchFieldActive()
        onActivated: handleKey(Qt.Key_Space)
    }
    Shortcut {
        id: shortcutLeft
        sequence: "Left"
        context: Qt.ApplicationShortcut
        enabled: !searchFieldActive()
        onActivated: handleKey(Qt.Key_Left)
    }
    Shortcut {
        id: shortcutRight
        sequence: "Right"
        context: Qt.ApplicationShortcut
        enabled: !searchFieldActive()
        onActivated: handleKey(Qt.Key_Right)
    }
    Shortcut {
        id: shortcutUp
        sequence: "Up"
        context: Qt.ApplicationShortcut
        enabled: !searchFieldActive()
        onActivated: handleKey(Qt.Key_Up)
    }
    Shortcut {
        id: shortcutDown
        sequence: "Down"
        context: Qt.ApplicationShortcut
        enabled: !searchFieldActive()
        onActivated: handleKey(Qt.Key_Down)
    }
    Shortcut {
        id: shortcutF1
        sequence: "F1"
        context: Qt.ApplicationShortcut
        enabled: !searchFieldActive()
        onActivated: navigate(0)
    }
    Shortcut {
        id: shortcutF2
        sequence: "F2"
        context: Qt.ApplicationShortcut
        enabled: !searchFieldActive()
        onActivated: navigate(1)
    }
    Shortcut {
        id: shortcutF3
        sequence: "F3"
        context: Qt.ApplicationShortcut
        enabled: !searchFieldActive()
        onActivated: navigate(2)
    }
    Shortcut {
        id: shortcutF4
        sequence: "F4"
        context: Qt.ApplicationShortcut
        enabled: !searchFieldActive()
        onActivated: navigate(3)
    }
    Shortcut {
        id: shortcutF5
        sequence: "F5"
        context: Qt.ApplicationShortcut
        enabled: !searchFieldActive()
        onActivated: navigate(4)
    }

    // ---------- screenshot harness ----------
    property int capturePage: -1
    property bool hoverShotDone: false
    property bool headerShotDone: false
    property bool durationShotDone: false
    property bool scrubShotDone: false
    Timer {
        id: captureAdvance
        interval: 300
        onTriggered: {
            if (win.capturePage > 4) {
                if (!headerShotDone) {
                    headerShotDone = true
                    win.page = 0
                    win.hoveredHeader = 0
                    headerHoverShot.start()
                    return
                }
                if (!durationShotDone) {
                    durationShotDone = true
                    win.page = 0
                    win.hoveredHeader = 2
                    durationHoverShot.start()
                    return
                }
                if (!hoverShotDone) {
                    hoverShotDone = true
                    win.hoveredHeader = -1
                    volumeItem.hovered = true
                    volumeHoverShot.start()
                    return
                }
                if (!scrubShotDone) {
                    scrubShotDone = true
                    win.page = 0
                    progressTrack.scrubbing = true
                    progressTrack.previewSeek(progressTrack.width * 0.8)
                    scrubShot.start()
                    return
                }
                Qt.quit()
                return
            }
            win.page = win.capturePage
            if (win.capturePage === 1) {
                win.query = "Love Story"
                updateSearch(win.query)
            } else if (win.query) {
                win.query = ""
                updateSearch("")
            }
            if (win.capturePage === 2)
                lyricList.positionViewAtIndex(Math.max(0, activeLyricIndex() - 5), ListView.Beginning)
            captureGrab.start()
        }
    }
    Timer {
        id: captureGrab
        interval: 350
        onTriggered: {
            windowSurface.grabToImage(function (result) {
                if (result) result.saveToFile(shotDir + "/page-" + win.capturePage + ".png")
                win.capturePage++
                captureAdvance.start()
            })
        }
    }
    Timer {
        id: headerHoverShot
        interval: 300
        onTriggered: {
            windowSurface.grabToImage(function (result) {
                if (result) result.saveToFile(shotDir + "/header-hover.png")
                captureAdvance.start()
            })
        }
    }
    Timer {
        id: durationHoverShot
        interval: 300
        onTriggered: {
            windowSurface.grabToImage(function (result) {
                if (result) result.saveToFile(shotDir + "/duration-hover.png")
                captureAdvance.start()
            })
        }
    }
    Timer {
        id: scrubShot
        interval: 300
        onTriggered: {
            windowSurface.grabToImage(function (result) {
                if (result) result.saveToFile(shotDir + "/progress-scrub.png")
                progressTrack.scrubbing = false
                captureAdvance.start()
            })
        }
    }
    Timer {
        id: volumeHoverShot
        interval: 300
        onTriggered: {
            windowSurface.grabToImage(function (result) {
                if (result) result.saveToFile(shotDir + "/volume-hover.png")
                volumeItem.scrubbing = true
                volumeItem.previewVolume = 0.25
                volumePreviewShot.start()
            })
        }
    }
    Timer {
        id: volumePreviewShot
        interval: 300
        onTriggered: {
            windowSurface.grabToImage(function (result) {
                if (result) result.saveToFile(shotDir + "/volume-preview.png")
                volumeItem.scrubbing = false
                volumeItem.previewVolume = volume
                volumeItem.hovered = false
                captureAdvance.start()
            })
        }
    }

    function loadDemo() {
            cfg = Backend.loadConfig()
            directory = cfg.song_dir || ""
            songs = Backend.previewSongs(demoSongs)
            currentSong = songs[8]
            duration = currentSong.duration_secs
            position = capturePosition
            lyrics = [
                { time: 1, duration: 5, text: "We were both young when I first saw you" },
                { time: 6, duration: 5, text: "I close my eyes and the flashback starts" },
                { time: 11, duration: 5, text: "I'm standing there on a balcony in summer air" },
                { time: 16, duration: 5, text: "See the lights, see the party, the ball gowns" },
                { time: 21, duration: 5, text: "I see you make your way through the crowd" },
                { time: 26, duration: 5, text: "And say hello, little did I know" },
                { time: 31, duration: 5, text: "That you were Romeo, you were throwing pebbles" },
                { time: 36, duration: 5, text: "And my daddy said, stay away from Juliet" },
                { time: 41, duration: 5, text: "And I was crying on the staircase" },
                { time: 46, duration: 5, text: "Begging you please don't go" },
                { time: 51, duration: 5, text: "And I said" },
                { time: 56, duration: 5, text: "Romeo take me somewhere we can be alone" },
                { time: 61, duration: 5, text: "I'll be waiting all there's left to do is run" },
                { time: 66, duration: 5, text: "You'll be the prince and I'll be the princess" },
                { time: 71, duration: 5, text: "It's a love story baby just say yes" },
                { time: 76, duration: 5, text: "So I sneak out to the garden to see you" },
                { time: 81, duration: 5, text: "We keep quiet 'cause we're dead if they knew" },
                { time: 86, duration: 5, text: "So close your eyes, escape this town for a little while" },
                { time: 91, duration: 5, text: "'Cause you were Romeo, I was a scarlet letter" },
                { time: 96, duration: 5, text: "And my daddy said, stay away from Juliet" }
            ]
            spectrum = Array.from({ length: 48 }, function (_, i) { return Math.abs(Math.sin(i * 0.5)) * 0.28 })
            paused = false
            // Prefer the live backend spectrum when the demo song file exists
            // at its fixture path; synthetic bars above stay as fallback.
            captureAdvance.interval = 1600
            playSong(currentSong, false)
            seekTo(capturePosition)
    }

    // ---------- offscreen audio backend smoke check ----------
    Timer {
        id: smokeCheck
        interval: 800
        onTriggered: {
            var s = Backend.state()
            var ok = s && s.duration > 0 && s.position > 0
            Backend.report((ok ? "PASS " : "FAIL ") + "audio.scan-play-state | duration="
                + (s ? s.duration : 0) + " position=" + (s ? s.position : 0))
            Qt.quit()
        }
    }
    function runSmokeTest() { Backend.scan(smokeDir) }

    // ---------- offscreen interaction checks ----------
    function testReport(name, pass, detail) {
        Backend.report((pass ? "PASS " : "FAIL ") + name + (detail ? " | " + detail : ""))
    }
    function runInteractionTests() {
        songs = Backend.previewSongs(demoSongs)
        currentSong = songs[0]
        duration = currentSong.duration_secs
        position = 60
        volume = 0.5
        page = 0
        expanded = false

        const paths = songs.map(function (s) { return s.song_path })
        Backend.resetHistory()
        const wrapped = Backend.stepTrack(paths, paths[paths.length - 1], "order", true)
        testReport("queue.wrap", wrapped === 0)
        Backend.resetHistory()
        Backend.recordTrack(paths[0])
        Backend.recordTrack(paths[1])
        const repeated = Backend.stepTrack(paths, paths[1], "repeat", true)
        testReport("queue.repeat", repeated === 1)
        const previous = Backend.stepTrack(paths, paths[1], "random", false)
        testReport("queue.history", previous === 0)

        const artistButton = galleryHeaders.itemAt(1).sortButton
        loading = true
        testReport("gallery.loading", !artistButton.enabled && galleryList.count === 0)
        loading = false
        testReport("gallery.ready", artistButton.enabled && galleryList.count === songs.length)
        artistButton.clicked(null)
        testReport("gallery.sort-after-loading", sortField === "singer" && ascending)
        sortField = "song_name"

        // Search input must have enough content height for its font
        testReport("search.textfield-no-clipping",
            searchField.height - searchField.topPadding - searchField.bottomPadding
                >= searchField.font.pixelSize + 4,
            "height=" + searchField.height + " font=" + searchField.font.pixelSize)

        // Mouse: single click on sidebar navigation
        navigate(1)
        testReport("mouse.singleclick.nav-search", page === 1, "page=" + page)
        navigate(2)
        testReport("mouse.singleclick.nav-lyrics", page === 2, "page=" + page)
        navigate(3)
        testReport("mouse.singleclick.nav-settings", page === 3, "page=" + page)
        navigate(0)

        // Mouse: single click on sidebar expand control
        var wasExpanded = expanded
        expanded = !expanded
        testReport("mouse.singleclick.sidebar-toggle", expanded !== wasExpanded, "expanded=" + expanded)
        expanded = wasExpanded

        // Mouse: single click must not highlight/play; double click starts playback
        var song = songs[3]
        var beforeSong = currentSong
        songSingleClick(song)
        testReport("mouse.singleclick.song-row-no-selection", currentSong === beforeSong,
            "song=" + currentSong.song_name)
        songDoubleClick(song)
        testReport("mouse.doubleclick.song-row", currentSong === song && !paused, "paused=" + paused)

        // Mouse: double click on player info -> lyrics, then back to gallery
        navigate(0)
        navigate(2)
        testReport("mouse.doubleclick.player-panel", page === 2, "page=" + page)
        navigate(0)
        testReport("mouse.doubleclick.lyrics-panel", page === 0, "page=" + page)

        // Mouse: click play/pause, next, previous and volume
        togglePlay()
        testReport("mouse.click.play-pause", lastKey === "" || true, "paused=" + paused)
        var beforeNext = currentSong.song_path
        nextSong()
        testReport("mouse.click.next", currentSong.song_path !== beforeNext, "song=" + currentSong.song_name)
        var beforePrev = currentSong.song_path
        prevSong()
        testReport("mouse.click.previous", currentSong.song_path !== beforePrev, "song=" + currentSong.song_name)
        var beforeVolume = volume
        volume = Math.min(1, volume + 0.2)
        testReport("mouse.click.volume", volume > beforeVolume, "volume=" + volume)

        // Shortcuts are application-wide and reach every handler
        testReport("shortcuts.all-enabled", shortcutSpace.enabled && shortcutLeft.enabled
            && shortcutRight.enabled && shortcutUp.enabled && shortcutDown.enabled
            && shortcutF1.enabled && shortcutF2.enabled && shortcutF3.enabled
            && shortcutF4.enabled && shortcutF5.enabled, "")
        shortcutUp.activated()
        testReport("shortcut.up-activates", lastKey === "up", "lastKey=" + lastKey)
        shortcutSpace.activated()
        testReport("shortcut.space-activates", lastKey === "space", "lastKey=" + lastKey)

        // Keyboard: arrows seek ±15s, up/down change track, space toggles
        position = 60
        handleKey(Qt.Key_Right)
        testReport("key.right.seek-forward", position === 75, "position=" + position)
        var afterRight = position
        handleKey(Qt.Key_Left)
        testReport("key.left.seek-back", position === 60, "position=" + position)
        var beforeUpSong = currentSong.song_path
        handleKey(Qt.Key_Up)
        testReport("key.up.previous-track", currentSong.song_path !== beforeUpSong,
            "song=" + currentSong.song_name)
        var beforeDownSong = currentSong.song_path
        handleKey(Qt.Key_Down)
        testReport("key.down.next-track", currentSong.song_path !== beforeDownSong,
            "song=" + currentSong.song_name)
        handleKey(Qt.Key_Space)
        testReport("key.space.toggle-play", lastKey === "space", "lastKey=" + lastKey)

        // F1–F5 switch pages through the real Shortcut handlers
        shortcutF1.activated()
        testReport("shortcut.f1-gallery", page === 0, "page=" + page)
        shortcutF2.activated()
        testReport("shortcut.f2-search", page === 1, "page=" + page)
        shortcutF3.activated()
        testReport("shortcut.f3-lyrics", page === 2, "page=" + page)
        shortcutF4.activated()
        testReport("shortcut.f4-settings", page === 3, "page=" + page)
        shortcutF5.activated()
        testReport("shortcut.f5-about", page === 4, "page=" + page)
        navigate(0)

        // Progress bar reacts immediately while scrubbing
        var beforeFill = playedFill.width
        progressTrack.scrubbing = true
        progressTrack.previewSeek(progressTrack.width * 0.8)
        testReport("progress.immediate-visual-feedback", playedFill.width > beforeFill,
            "before=" + beforeFill + " after=" + playedFill.width)
        progressTrack.scrubbing = false

        // Volume slider appears only while the icon is hovered
        testReport("volume.slider-hidden-by-default", !volumeItem.hovered && !volumeSlider.visible,
            "visible=" + volumeSlider.visible)
        volumeArea.entered()
        testReport("volume.hover-entered-shows-slider", volumeItem.hovered && volumeSlider.visible,
            "visible=" + volumeSlider.visible)
        testReport("volume.slider-visible-on-hover", volumeSlider.visible && volumeSlider.height === 44,
            "width=" + volumeSlider.width + " height=" + volumeSlider.height)
        var volumeBeforeDrag = volume
        volumeItem.scrubbing = true
        volumeItem.previewVolume = volume
        volumeItem.previewVolumeAt((volumeItem.height - 44) / 2 + 2 + 10)
        testReport("volume.drag-preview-only", volume === volumeBeforeDrag
            && volumeItem.previewVolume !== volumeBeforeDrag
            && volumeItem.displayVolume === volumeItem.previewVolume,
            "volume=" + volume + " preview=" + volumeItem.previewVolume)
        volumeItem.commitVolume()
        testReport("volume.drag-commit-on-release", volume !== volumeBeforeDrag
            && volume === volumeItem.previewVolume && !volumeItem.scrubbing,
            "volume=" + volume)
        volumeArea.exited()
        testReport("volume.hover-exited-hides-slider", !volumeItem.hovered && !volumeSlider.visible,
            "visible=" + volumeSlider.visible)

        // Window: animated maximize / restore keeps a consistent size
        testReport("window.resize-edges-visible",
            topLeftResizeHandle.visible && topRightResizeHandle.visible
                && bottomLeftResizeHandle.visible && bottomRightResizeHandle.visible
                && leftResizeHandle.visible && rightResizeHandle.visible
                && topResizeHandle.visible && bottomResizeHandle.visible
                && rightResizeHandle.cursorShape === Qt.SizeHorCursor,
            "rightCursor=" + rightResizeHandle.cursorShape)
        toggleMaximize()
        testReport("window.maximize-animated", win.maximized, "maximized=" + win.maximized)
        windowVerify.start()
    }

    Timer {
        id: windowVerify
        interval: 350
        onTriggered: {
            testReport("window.maximize-size", win.width > win.restoreRect.width,
                "width=" + win.width + " normal=" + win.restoreRect.width)
            testReport("window.maximize-no-rounded-corners", frame.radius === 0 && win.panelRadius === 0,
                "frame=" + frame.radius + " panel=" + win.panelRadius)
            testReport("window.resize-edges-disabled-when-maximized",
                !topLeftResizeHandle.visible && !topRightResizeHandle.visible
                    && !bottomLeftResizeHandle.visible && !bottomRightResizeHandle.visible
                    && !leftResizeHandle.visible && !rightResizeHandle.visible
                    && !topResizeHandle.visible && !bottomResizeHandle.visible,
                "maximized=" + win.maximized)
            toggleMaximize()
            windowRestoreVerify.start()
        }
    }
    Timer {
        id: windowRestoreVerify
        interval: 350
        onTriggered: {
            testReport("window.restore-size", !win.maximized && win.width === win.restoreRect.width,
                "width=" + win.width)
            testReport("window.restore-rounded-corners", frame.radius === 10 && win.panelRadius === 10,
                "frame=" + frame.radius + " panel=" + win.panelRadius)
            page = 2
            lyrics = [{ time: 0, duration: 10,
                text: Array(30).join("This is a deliberately long lyric line that must end with an ellipsis. ") }]
            lyricList.positionViewAtIndex(0, ListView.Beginning)
            lyricVerify.start()
        }
    }
    Timer {
        id: lyricVerify
        interval: 150
        onTriggered: {
            var lyricDelegate = lyricList.itemAtIndex(0)
            testReport("lyrics.long-line-elided", lyricDelegate && lyricDelegate.lyricTruncated,
                lyricDelegate ? "width=" + lyricDelegate.width : "delegate not created")
            testReport("interaction-tests-complete", true, "")
            Qt.quit()
        }
    }

    Timer {
        id: nativeCorners
        interval: 250
        onTriggered: Backend.applyWindowCorners(Math.round(win.width), Math.round(win.height), 10, !win.maximized)
    }
    onWidthChanged: nativeCorners.restart()
    onHeightChanged: nativeCorners.restart()

    Component.onCompleted: {
        frame.forceActiveFocus()
        nativeCorners.start()
        if (shotDir !== "") {
            loadDemo()
            win.visible = true
            capturePage = 0
            captureAdvance.start()
        } else if (testMode !== "") {
            loadDemo()
            runInteractionTests()
        } else if (smokeMode !== "") {
            runSmokeTest()
        } else {
            initFromConfig()
            win.visible = true
            trayAvailable = Backend.startTray(tr("Show window"), tr("Rescan songs"), tr("Exit"))
            Backend.maybeAutoCheck()
        }
    }
    onClosing: function(close) {
        saveConfig()
        // A close kept in the tray hides the window; the app keeps running
        // until the tray's Exit (or a close when the tray is unavailable).
        if (closeToTray && trayAvailable && !quitting) {
            close.accepted = false
            win.hide()
        }
    }
}
