# Mario Highway / Mario Beach – Mario Kart Wii Custom Track

Die Strecken des Mario Cups aus *Mario Kart Arcade GP* als ein Custom Track für **Mario Kart Wii**, Slot **Luigis Piste** (`beginner_course`).

![Übersicht](dist/vorschau/uebersicht.jpg)

▶ [Animierte Streckenvorschau mit Musik](dist/vorschau/streckenvorschau.mp4) (20 s, 1920×1080)

## Dateien (`dist/`)

| Datei | Zweck |
|---|---|
| `beginner_course.szs` | die Strecke für den Slot Luigis Piste |
| `MKAGP_Mario_Highway_v1.0_beginner_course.szs` | dieselbe Datei, nur umbenannt |
| `musik/n_Circuit32_n.brstm`, `n_Circuit32_f.brstm` | Musik (normal / letzte Runde, 10 % schneller), nahtlose Schleife |
| `MKAGP_Mario_Highway_v1.0_Riivolution.zip` | alles fertig für die SD-Karte |
| `MKAGP_Mario_Highway_v1.0_SZS.zip` | beide `.szs` als ZIP, falls der Browser beim Download `.txt` anhängt |
| `MKAGP_Mario_Highway_Wiki.txt` | Text für die Custom-Mario-Kart-Wiki (Felder mit `XXXX` ausfüllen) |
| `vorschau/` | acht Vorschaubilder in 1920×1080, Übersicht, Video |

## Einbauen

**Riivolution:** ZIP auf die SD-Karte entpacken, im Riivolution-Menü „Strecke (Luigis Piste)“ auf „An“ stellen, starten.

**Von Hand (z. B. Dolphin mit extrahiertem Spiel):** `beginner_course.szs` nach `Race/Course/` kopieren, dieselbe Datei zusätzlich
als `beginner_course_d.szs` (geteilter Bildschirm), die beiden `.brstm` nach `sound/strm/`. Vorher die Originale sichern.

## Zwei Wege

An der Anzeigetafel geht es rechts auf den **Highway** (Runde 1) und geradeaus zum **Beach** (Runden 2 und 3), wie im Vorbild.
Mario Kart Wii kann Wege ohne Codes nicht je Runde sperren, deshalb sind **immer beide offen**. Der Highway ist kürzer
(136.000 gegen 217.000 Einheiten je Runde); als Ausgleich hat der Beach neun Boostfelder, die es im Vorbild nicht gibt.
`build.py … beach` baut eine Fassung mit gesperrtem Highway.

## Wie die Strecke entstanden ist

**Nachbau nach einem Video** der Strecke (Mario-Kart-8-Deluxe-Fassung), keine Übernahme von Originalmodellen: Grundriss aus der eingeblendeten Minikarte,
Schilder, Bögen, Fels, Gras und Himmel aus entzerrten Videobildern, Höhen und Formen nach dem Bild modelliert.

Enthalten: Kollision, 4 KI-Routengruppen, 106 Checkpoints, 28 Itemboxen, 27 Respawnpunkte, Kameras, Minikarte, Animationen (Meer, Boosts, Ballons, Luftschiff).

**Geprüft:** `wszst CHECK` ohne Warnungen; `../tools/validate.py` kontrolliert an der fertigen Datei Boden und Wände entlang beider Wege,
Itemboxen, Startplätze, Respawns und Checkpoints. **Im Spiel ist die Strecke noch nicht getestet.**
Die Vorschau ist aus der fertigen SZS gerendert, nicht im Spiel aufgenommen; Karts und Itemboxen sind darin nicht zu sehen.

## Neu bauen

Voraussetzungen wie bei [Hot Top Volcano](../README.md#neu-bauen), aus diesem Ordner:

```bash
python3 tools/make_textures.py <video.mp4> textures
python3 tools/build.py <referenz-ordner> <arbeitsordner> <wiimms-bin> [beach]
python3 ../tools/validate.py <arbeitsordner>/arc <wiimms-bin> <tmp>
python3 ../tools/export_scene.py <arbeitsordner>/arc <scene.json>
python3 tools/make_preview.py <scene.json> <musik> dist/vorschau <tmp> video
```
