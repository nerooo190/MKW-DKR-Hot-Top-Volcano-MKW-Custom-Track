# DKR Hot Top Volcano – Mario Kart Wii Custom Track

„Hot Top Volcano“ aus *Diddy Kong Racing* (N64) als Custom Track für **Mario Kart Wii**, Slot **Daisy Circuit**.

**Zweite Strecke in diesem Repo:** [Mario Highway / Mario Beach](mario_highway/README.md) (Slot Luigis Piste)

![Übersicht](dist/vorschau/uebersicht.jpg)

▶ [Animierte Streckenvorschau mit Musik](dist/vorschau/streckenvorschau.mp4) (20 s)

## Dateien (`dist/`)

| Datei | Zweck |
|---|---|
| `senior_course.szs` | die Strecke für den Slot Daisy Circuit |
| `DKR_Hot_Top_Volcano_v1.1_old_senior_course.szs` | dieselbe Datei, nur umbenannt |
| `musik/n_Daisy32_n.brstm`, `n_Daisy32_f.brstm` | Musik (normal / letzte Runde, 10 % schneller), nahtlose Schleife |
| `riivolution/DKR_Hot_Top_Volcano.xml` | Riivolution-Patch für Strecke und Musik |
| `DKR_Hot_Top_Volcano_v1.1_Riivolution.zip` | alles fertig für die SD-Karte |
| `DKR_Hot_Top_Volcano_v1.1_SZS.zip` | beide `.szs` als ZIP, falls der Browser beim Download `.txt` anhängt |
| `vorschau/` | acht Vorschaubilder, Übersicht, Video |

## Einbauen

**Riivolution:** ZIP auf die SD-Karte entpacken, im Riivolution-Menü „Strecke (Daisy Circuit)“ auf „An“ stellen, starten.

**Von Hand (z. B. Dolphin mit extrahiertem Spiel):** `senior_course.szs` nach `Race/Course/` kopieren, dieselbe Datei zusätzlich
als `senior_course_d.szs` (geteilter Bildschirm), die beiden `.brstm` nach `sound/strm/`. Vorher die Originale sichern.

## Änderungen

**1.1**
- Sprungrampe: gestreifte Leuchtkante, Leitstreifen davor und zwei Pfeile nach oben
- Dinosaurier: abgerundete Kollision, die auch den Schwanz einschließt, mit „weicher“ Wand
- Ringe: Boostfeld so breit wie der Ring (vorher gut halb so breit)
- weiche Schatten unter Dinosaurier, Toren, Ringen und Schildern sowie an Felsen und Wänden

**1.0** Erste Fassung

## Wie die Strecke entstanden ist

Es lag kein N64-ROM vor. Die Strecke ist daher ein **Nachbau nach dem Gameplay-Video**, keine 1:1-Übernahme der Originalmodelle:
Der Streckenverlauf stammt aus der eingeblendeten Minikarte, die Texturen aus entzerrten Videobildern, Höhen und Formen sind nach dem Bild modelliert.
Für Karts angepasst: feste Übergänge über die Lava, eine Sprungrampe, etwas breitere Wege.

Enthalten: Kollision, 10 KI-Routengruppen mit drei Gabelungen, 62 Checkpoints, 44 Itemboxen, 21 Respawnpunkte, Kameras, Minikarte,
Animationen (Lava, Fontänen, Boosts, Dinosaurier, Flugsaurier).

**Geprüft:** `wszst CHECK` ohne Warnungen; `tools/validate.py` kontrolliert an der fertigen Datei Boden und Wände entlang aller KI-Routen,
Itemboxen, Startplätze, Respawns, Checkpoints und simulierte Sprünge. Version 1.0 wurde im Spiel getestet und läuft gut; die Änderungen aus 1.1 sind dort noch nicht getestet.

Die Vorschau ist aus der fertigen SZS gerendert, nicht im Spiel aufgenommen. Itemboxen und Karts sind darin nicht zu sehen.

## Neu bauen

`tools/` enthält alles; benötigt werden Python (NumPy, SciPy, Pillow), gcc, ffmpeg, Node mit Playwright und three.js, die
[Wiimms SZS Tools](https://szs.wiimm.de) und eine entpackte Referenzstrecke (für Itembox-Modell, Posteffekte und Materialvorlagen).

```bash
python3 tools/make_textures.py <video.mp4> textures
python3 tools/build.py <referenz-ordner> <arbeitsordner> <wiimms-bin>
python3 tools/validate.py <arbeitsordner>/arc <wiimms-bin> <tmp>
python3 tools/make_music.py <musik.mp3> <ausgabe> <tmp>
python3 tools/export_scene.py <arbeitsordner>/arc scene.json
python3 tools/make_preview.py scene.json <musik.mp3> <ausgabe> <tmp> stills   # bzw. video
```

## Quellen

*Diddy Kong Racing* © Rare / Nintendo, *Mario Kart Wii* © Nintendo. Musik laut Datei-Tags: „Hot Top Volcano“ von Bknapp,
Album „WizPig (Diddy Kong Racing)“, 2020. Itembox-Modell und Posteffekte stammen aus der Beispielstrecke „DKR Fossil Canyon“.
