# Änderungen auf Branch `feature/regon-scenarios-implementation`

Ziel des Branches: eDisGo mit den reGon-Szenarien aus der reGon-Datenbank
(`regon_dev_29-11`) nutzbar machen. Bus-, Bahn-, Rechenzentren- und
Kraftwerksimport sind nicht Teil dieses Branches (macht ein anderer Kollege).

## 1. Neue Szenarien

Gültige Szenarien sind jetzt zentral in `edisgo/tools/tools.py` definiert:

```python
SCENARIOS = ("eGon2035", "eGon100RE", "status2024", "reGon2037", "reGon2045")
```

`validate_scenario()` prüft standardmäßig gegen diese Liste. `eGon2035` und
`eGon100RE` bleiben gültig. Die drei reGon-Szenarien stehen zusätzlich in
`REGON_SCENARIOS` (ebenfalls in `tools.py`). Für sie werden Ladepunkte,
Wärmepumpen und Heimspeicher mit dem abgeglichen, was schon im Netz ist
(Abschnitte 3 und 8).

## 2. Haushaltslasten (`edisgo/io/timeseries_import.py`)

Die Skalierungsfaktoren der Zensuszellen kommen aus
`demand.egon_household_electricity_profile_in_census_cell`. Neue Zuordnung
Szenario → Spalte:

| Szenario   | Spalte        |
|------------|---------------|
| eGon2021   | kein Faktor (1.0) |
| eGon2035   | `factor_2035` |
| status2024 | `factor_2024` |
| reGon2037  | `factor_2037` |
| reGon2045  | `factor_2045` |
| sonstige (eGon100RE) | `factor_2050` (wie bisher) |

Hinweise:

- Die Zuordnung ist bestätigt: eGon-data bildet die Spalte als
  `factor_<Jahr des Szenarios>` (`hh_profiles.py`, `get_scenario_year()` =
  letzte vier Zeichen des Szenarionamens). In `regon_dev_29-11` sind
  `factor_2024`, `factor_2037` und `factor_2045` vollständig gefüllt. Der
  Tabellenkommentar (oemetadata) ist veraltet und nennt nur `factor_2035` und
  `factor_2050`.
- In der reGon-Datenbank ist `factor_2035` leer und `factor_2050` existiert
  nicht. eGon2035 und eGon100RE funktionieren dort deshalb für Haushaltslasten
  nicht (bestehendes Verhalten, nicht geändert).
- Gebäude ohne Faktor fallen weiterhin ohne Warnung aus dem Ergebnis.

Live-Test mit Netz 4 (40436) gegen `regon_dev_29-11`, alle konventionellen
Lasten über `electricity_demand_oedb()` (1.079 Haushalte, 161 GHD, 2
Industrie). In allen drei Szenarien bekommt jede Last ein Profil, ohne NaN
und ohne Nullprofile.

| | status2024 | reGon2037 | reGon2045 |
|---|---|---|---|
| Haushalte: Jahresverbrauch | 6.180 MWh | 4.642 MWh | 4.256 MWh |
| Haushalte: Spitze der Summe | 2,0 MW | 1,5 MW | 1,4 MW |
| GHD: Jahresverbrauch | 33.132 MWh | 24.820 MWh | 23.929 MWh |
| GHD: Spitze der Summe | 8,7 MW | 6,7 MW | 6,4 MW |
| Industrie: Jahresverbrauch | 3.414 MWh | 5.519 MWh | 6.329 MWh |
| Industrie: Spitze der Summe | 0,4 MW | 0,7 MW | 0,8 MW |

Gegenproben:

- Der Haushaltsverbrauch fällt um denselben Faktor wie die deutschlandweite
  Summe in `demand.egon_demandregio_hh` (2037: 0,75 zu 0,75; 2045: 0,69 zu
  0,69).
- Bei status2024 ist die Spitze von GHD (8,731 MW) und Industrie (0,432 MW)
  genau die Summe der `p_set` aus ding0. Bei Haushalten liegt die ding0-Summe
  höher (3,8 MW), weil ding0 die einzelnen Spitzen addiert, die nicht
  gleichzeitig auftreten.

## 3. Wärmepumpen

- `HeatPump.set_cop()` (`edisgo/network/heat.py`) nimmt den Parameter
  `scenario` an. Standard bleibt `"eGon2035"`.
- `EDisGo.import_heat_pumps()` gibt bei den reGon-Szenarien das Szenario an
  `set_cop()` weiter. Für eGon2035 und eGon100RE bleibt es wie bisher bei
  `"eGon2035"`, damit sich deren Ergebnisse nicht ändern.
- `efficiency_resistive_heaters_oedb()` (`edisgo/io/heat_pump_import.py`) liest
  den Wirkungsgrad der Heizstäbe aus dem jeweiligen Szenario. Fehlt er (z. B.
  bei `status2024`), wird jetzt ein klarer `ValueError` geworfen statt eines
  unverständlichen Folgefehlers.

### Abgleich von Wärmepumpen und Heimspeichern (nur reGon-Szenarien)

Bisher hat der Import alle Wärmepumpen und Heimspeicher der Datenbank
zusätzlich zu denen aus ding0 angeschlossen. Bei status2024 wären die Anlagen
damit doppelt im Netz gewesen. Für die reGon-Szenarien werden sie jetzt über
die `building_id` abgeglichen (mit `match_components()`):

- **gleich oder Leistung geändert:** Anlage behält Name und Netzanschluss.
  Wärmepumpen bekommen `p_set` und `weather_cell_id` des Szenarios (ding0
  liefert keine Wetterzelle, sie ist für den COP nötig), Heimspeicher `p_nom`
  und `max_hours`.
- **nicht mehr im Szenario:** Anlage wird entfernt.
- **neu:** wird wie bisher angeschlossen (bestehender Code unverändert).

Weitere Punkte:

- Nur Wärmepumpen in Einzelgebäuden werden abgeglichen. Fernwärme-Wärmepumpen
  und Heizstäbe werden wie bisher angeschlossen, ding0 liefert keine.
- Heimspeicher der Datenbank werden vorher pro Gebäude zusammengefasst, wie in
  ding0 (Leistung und Kapazität summiert).
- COP und Wärmebedarf werden für alle Wärmepumpen des Szenarios gesetzt, also
  auch für die behaltenen.
- Für eGon2035 und eGon100RE bleibt alles wie bisher.
- Dazu nötige Änderung in `edisgo/io/ding0_import.py`: Die Spalte
  `building_id` der Speicher aus neueren ding0-Netzen wird beim Einlesen
  behalten (vorher verworfen).

Ergebnis mit Netz 4 (40436) gegen `regon_dev_29-11`:

| | status2024 | reGon2037 | reGon2045 |
|---|---|---|---|
| Wärmepumpen (Netz: 24) | 24 unverändert | 24 unverändert, 702 neu | 23 unverändert, 1 entfernt, 837 neu |
| Heimspeicher (Netz: 25) | 25 unverändert | 23 unverändert, 2 Leistung geändert, 1.123 neu | 22 unverändert, 3 Leistung geändert, 1.122 neu |
| Leistung Wärmepumpen | 1,2 MW | 38,6 MW | 44,2 MW |
| Leistung Heimspeicher | 0,2 MW | 8,7 MW | 9,4 MW |

Bei status2024 bleibt das Netz unverändert. Es gibt keine doppelten Anlagen
pro Gebäude, und alle Wärmepumpen haben COP und Wärmebedarf.

Offene Frage: Steigt die Leistung einer behaltenen Wärmepumpe oder eines
behaltenen Speichers so stark, dass sie eigentlich auf eine höhere
Spannungsebene gehört, bleibt sie am alten Anschluss (wie bei den
Ladepunkten, Abschnitt 8, Frage 4). In Netz 4 kommt das nicht vor.

## 4. Abgleich von Komponenten zwischen Szenarien (neu)

Neues Modul `edisgo/tools/component_matching.py` mit
`match_components(existing, new, ...)`.

Zweck: Beim Import eines neuen Szenarios in ein Netz, das schon Komponenten
eines anderen Szenarios enthält, für jede Komponente feststellen, ob sie
`unchanged`, `capacity_changed`, `replaced`, `removed` oder `new` ist.

Abgleich in zwei Schritten:

1. über eine ID-Spalte (z. B. `building_id`, MaStR-Nummer), falls vorhanden.
   Gleiche ID = dieselbe Komponente → `unchanged` oder `capacity_changed`.
2. für den Rest über den Standort: nächste Komponente innerhalb von
   `max_distance` Metern, eins zu eins, optional nur gleicher Typ
   (`type_col`). Über den Ort gepaart = Ersatz an gleicher Stelle →
   `replaced`. Die alte und neue Leistung stehen in `p_existing` und `p_new`.

Die Funktion ändert das Netz nicht, sie klassifiziert nur. Sie ist generisch
und kann auch für den Kraftwerksimport genutzt werden. Bisher nutzt sie nur der
E-Mobilitäts-Import (Abschnitt 8), und zwar nur den Abgleich über die ID. Der
Abgleich über den Ort ist für Komponenten ohne stabile ID gedacht, z. B. PV und
Wind in reGon2037, die anders als in status2024 keine `source_id` haben.

### Komponenten, die an gleicher Stelle ersetzt werden

| Fall | Beispiel | Ergebnis |
|---|---|---|
| Gleiche ID, gleiche Leistung | WP im selben Gebäude, 10 → 10 kW | `unchanged` |
| Gleiche ID, andere Leistung | WP im selben Gebäude, 10 → 15 kW | `capacity_changed` |
| Neue ID, gleicher Ort, gleicher Typ | PV ersetzt, neue MaStR-Nummer | `replaced` |
| Neue ID, gleicher Ort, anderer Typ, mit `type_col` | Gaskraftwerk → Batteriespeicher | alt `removed`, neu `new` |
| Neue ID, gleicher Ort, anderer Typ, ohne `type_col` | Gaskraftwerk → Batteriespeicher | `replaced` |

### Offene Fragen

1. **Typwechsel:** Soll ein Ersatz durch einen anderen Typ (z. B. Gas →
   Speicher) als Entfernung plus Neubau gelten, oder übernimmt die neue
   Anlage den alten Netzanschluss?
   Befund: Bei Kraftwerken modelliert reGon-data den Ersatz selbst. In
   `supply.egon_power_plants` haben Wasserstoff-Kraftwerke in `sources.site`
   z. B. `conversion` oder `freed connection`, und `source_id.replaced_units`
   nennt die MaStR-Nummern der ersetzten Anlagen (ersetzt wurden v. a. Gas,
   Kohle, Braunkohle; meist 0 m Abstand). Damit gibt es dort eine
   ID-Verknüpfung und der Ortsabgleich ist nicht nötig. Ob die neue Anlage den
   alten Anschluss übernimmt, ist noch zu entscheiden (Kraftwerksimport).
2. **Abstand:** Welcher Radius gilt als „gleiche Stelle“? Die Analyse der
   Solaranlagen ergab 50 m (108 von 118 gefunden). Für Kraftwerke ist
   eventuell ein anderer Wert sinnvoll, abzustimmen mit dem Kraftwerksimport.
   Befund: Es gibt keine verbindliche Quelle. ding0 nutzt 50 m nur für die
   Zuordnung von Heim-Ladepunkten zu Gebäuden
   (`charging_point_home_max_distance`), eDisGo schließt Komponenten innerhalb
   von 20 m direkt an einen Bus an (`max_distance_from_target_bus`).

## 5. Bugfix: Worst-Case-Zeitreihen von Ladepunkten

In `TimeSeries._worst_case_charging_points()` (`edisgo/network/timeseries.py`)
wurde die Tabelle der Skalierungsfaktoren leer angelegt und zellenweise
befüllt. Dadurch hatten die Ladepunkt-Zeitreihen den Datentyp `object`, und
`EDisGo.analyze()` brach mit
`ValueError: scipy.sparse does not support dtype object` ab. Die Faktoren
werden jetzt in `float` umgewandelt. Betroffen war jedes Netz mit
Ladepunkten und Worst-Case-Analyse.

## 6. Neue Testnetze

Beide Netze wurden mit ding0 (`v0.2.1-321-g515b1c13`) aus der reGon-Datenbank
`regon_dev_29-11`, Szenario `status2024`, erzeugt. Sie enthalten bereits
Wärmepumpen, Heimspeicher und Ladepunkte.

| Ordner | MS-Netz | Größe | Verwendung |
|---|---|---|---|
| `tests/data/ding0_test_network_4` | 40436 | 1,4 MB | realistisches Netz, 31 NS-Netze, 1.201 Gebäude |
| `tests/data/ding0_test_network_5` | 35792 | 0,2 MB | kleines Netz für schnelle Tests, 6 NS-Netze, 98 Gebäude |

Pfade in `tests/conftest.py`: `pytest.ding0_test_network_4_path` und
`pytest.ding0_test_network_5_path`.

Wichtig: Netze aus früheren Datenbankständen (z. B.
`status2024_regon_dev_06-11`) passen nicht zu `regon_dev_29-11`. Netz-IDs
und Gebäude-IDs wurden bei der Neuberechnung neu vergeben.

## 7. Tests

- `tests/tools/test_component_matching.py` (neu)
- `tests/tools/test_tools.py`: neue Szenarien in `validate_scenario`
- `tests/io/test_heat_pump_import.py`: Fehler bei fehlendem Heizstab-Wirkungsgrad;
  Abgleich der Wärmepumpen für reGon und unverändertes Verhalten für eGon2035
  (Netz 5, gemockte DB-Abfragen)
- `tests/io/test_storage_import.py`: Abgleich der Heimspeicher für reGon
  (Netz 5, gemockte DB-Abfragen)
- `tests/network/test_heat.py`: Szenario wird in `set_cop()` durchgereicht
- `tests/network/test_timeseries.py`: Lastfluss mit Ladepunkten (Netz 5)
- `tests/io/test_electromobility_import.py`: Import LKW-Laden (gemockte
  DB-Abfragen, Netz 5, inkl. Worst Case und Lastfluss)
- `tests/flex_opt/test_costs.py`: Netzanschlusskosten (Netz 5)
- `tests/io/test_electromobility_import.py`: Import reGon-E-Mobilität mit
  gemockten DB-Abfragen (Netz 5). Die Ladestandorte liegen wie in der
  Datenbank in EPSG:3035. Getestet werden auch ein Heim-Standort, der zu weit
  von jedem Gebäude entfernt ist, und ein Busdepot, das erhalten bleibt.

## 8. E-Mobilität (MIT/LGV) für reGon-Szenarien

Neuer Importpfad in `edisgo/io/electromobility_import.py`:
`import_electromobility_from_regon()`. Er wird von
`EDisGo.import_electromobility(data_source="oedb", scenario=...)` automatisch
für `status2024`, `reGon2037` und `reGon2045` genutzt (`REGON_SCENARIOS`). Für
`eGon2035` und `eGon100RE` bleibt der alte Pfad unverändert.

Datenquellen (Schema `demand`):

| Tabelle | Verwendung |
|---|---|
| `egon_ev_mit_lgv_charging_location` | Ladestandorte des Netzes (`mv_grid_id`) mit Spannungsebene, Anzahl Ladepunkte, Leistung, Use-Case, Geometrie |
| `egon_ev_mit_lgv_location_events` | Ladevorgänge (`event_ids`) je Standort |
| `egon_ev_mit_lgv_trip` | Ladevorgänge → `charging_processes_df` |
| `egon_ev_mit_lgv_metadata` | SimBEV-Konfiguration → `simbev_config_df` (`eta_cp`, `stepsize`, `start_date`, `end_date`, `soc_min`) |

Ablauf:

1. Die Standorte sind in reGon-data schon einem Netz und einer Spannungsebene
   zugeordnet. Die Verteilung auf potenzielle Ladeparks
   (`distribute_charging_demand`) entfällt. Jeder Standort ist ein Ladepark
   (`charging_park_id = location_id`).
2. Heim-Standorte (`home_detached`, `home_apartment`) auf Spannungsebene 7
   werden wie in ding0 dem nächsten Gebäude des Netzes bis 50 m
   (`max_distance_home`) zugeordnet und pro Gebäude zu einem Ladepark
   zusammengefasst. ID des Ladeparks = kleinste `location_id` des Gebäudes.
   Heim-Standorte ohne Gebäude in 50 m werden eigene Ladeparks.
3. Sektor (eDisGo kennt nur `home`, `work`, `public`, `hpc`) wie in ding0
   (`REGON_CHARGING_POINT_SECTORS`): depot/work → work, street/retail →
   public, urban_fast/highway_fast → hpc, home_* → home. Gilt für die
   Ladepunkte und für `use_case` der Ladevorgänge.
4. Abgleich mit den Ladepunkten im Netz über `match_components()`:
   - Nicht-Heim-Ladepunkte über `source_id` = `charging_location_<location_id>`
     (die `location_id` ist über alle Szenarien gleich),
   - Heim-Ladepunkte über `building_id`.
   - Ladepunkte mit einer anderen `source_id` (z. B. Busdepots aus ding0,
     `bus_depot_<id>`) gehören nicht zu diesen Daten und bleiben unverändert.
5. Aktionen:
   - gefunden (`unchanged` / `capacity_changed`): Ladepunkt behält Name und
     Netzanschluss, `p_set` wird auf den Wert des Szenarios gesetzt,
   - `removed`: Ladepunkt wird mit Zeitreihen entfernt,
   - `new`: Heim-Ladepark an den Bus seines Gebäudes, alle anderen über
     `integrate_component_based_on_geolocation()` mit der Spannungsebene aus
     der Datenbank. Spalten `source_id` und `use_case` werden mitgeschrieben.

Die Ladezeitreihen werden wie bisher mit `EDisGo.apply_charging_strategy()`
gesetzt. Flexibilitätsbänder funktionieren unverändert.

Dazu nötige Änderung in `edisgo/io/ding0_import.py`: Die Spalten
`source_id` und `use_case` der Lasten aus neueren ding0-Netzen werden beim
Einlesen behalten (vorher verworfen). Ohne sie können die Ladepunkte aus
ding0 nicht wiedergefunden werden.

Ergebnis mit Netz 4 (40436) gegen `regon_dev_29-11`:

| | status2024 | reGon2037 |
|---|---|---|
| Ladepunkte vorher → nachher | 185 → 185 | 185 → 994 |
| unverändert / Leistung geändert / entfernt / neu | 185 / 0 / 0 / 0 | 66 / 118 / 1 / 810 |
| Leistung Ladepunkte | 5,2 MW | 38,2 MW |
| Ladevorgänge | 34.198 | 323.661 |
| Dauer Import | 12 s | 66 s |

Bei status2024 bleibt das ding0-Netz exakt unverändert (Worst-Case-Lastfluss
identisch). Bei reGon2037 konvergiert der Worst-Case-Lastfluss ohne
Netzausbau nicht. Ursache ist die gesamte Ladeleistung (5,2 → 38,2 MW) im
nicht ausgebauten Netz, nicht die 14 Ladepunkte mit höherer Spannungsebene
(Frage 4). Getestet: Auch mit diesen 14 neu angeschlossen, mit ihrer alten
Leistung, ohne die neuen Ladepunkte oder mit allen Ladepunkten × 0,5
konvergiert er nicht. Erst bei × 0,25 konvergiert er, mit minimaler Spannung
0,62 pu und Leitungsauslastung bis 2,3.

Unterschied zu eGon: Dort ist `p_set` die Netzanschlussleistung mit
Gleichzeitigkeitsfaktor (`determine_grid_connection_capacity`, 0,45 über
1 MW). Bei reGon ist `p_set` die Summe der Nennleistungen, wie in ding0.

### Offene Fragen E-Mobilität

Aktuell umgesetzt ist jeweils die in Klammern genannte Variante. Sie ist
nicht fachlich bestätigt.

1. **Heim-Ladepunkte:** Pro Gebäude zusammenfassen wie in ding0, oder ein
   Ladepunkt pro Standort? (umgesetzt: pro Gebäude)
   Befund: Der Tabellenkommentar von `egon_ev_mit_lgv_charging_location`
   empfiehlt „one charging park per location“. ding0 fasst pro Gebäude
   zusammen, und nur so bleibt das status2024-Netz unverändert. Einen
   Gebäudeschlüssel gibt es in der Tabelle nicht (`candidate_uid` passt zu
   keiner `building_id`), die Zuordnung geht also nur über den Ort.
2. **Sektor-Zuordnung:** Ist die Zuordnung aus ding0 richtig, z. B. depot →
   work und retail → public? (umgesetzt: wie ding0)
   Befund: Sie passt zur Einteilung in eGon-data in flexibel (depot, home_*,
   work) und unflexibel (street, retail, urban_fast, highway_fast). In eDisGo
   werden `public` und `hpc` ungesteuert geladen, `home` und `work` sind
   flexibel. Nebeneffekt: Depots bekommen die Worst-Case-Faktoren von `work`.
3. **Importpfad:** Eigene Funktion oder Auswahl je Szenario in
   `import_electromobility(data_source="oedb")`? (umgesetzt: beides, die
   eigene Funktion wird je Szenario automatisch aufgerufen)
4. **Spannungsebene ändert sich:** In Netz 4 haben 14 (reGon2037) bzw. 17
   (reGon2045) behaltene Ladepunkte in der Datenbank eine höhere
   Spannungsebene als in status2024, z. B. ein Arbeitsplatz-Ladepunkt von
   22 kW (Ebene 7) auf 308 kW (Ebene 5). Sollen sie neu angeschlossen werden?
   (umgesetzt: bleiben am alten Anschluss, nur `p_set` wird angepasst)
   Befund: Das ist nicht der Grund für den nicht konvergierenden Lastfluss
   (siehe oben). Vorlage in eDisGo: Generatoren, deren Spannungsebene durch
   mehr Leistung steigt, werden entfernt und an ihren alten Koordinaten neu
   angeschlossen (`generators_import.py`). Offen bleibt dann, welche Ebene
   gilt: die aus der Datenbank (gilt für den ganzen Netzanschluss, also auch
   für andere Standorte am selben Ort) oder die aus der eigenen Leistung des
   Ladepunkts.
5. **Heim-Standort wechselt die Spannungsebene:** Ein Heim-Standort, der in
   status2024 auf Ebene 7 lag (am Gebäude zusammengefasst) und im neuen
   Szenario auf Ebene 5 liegt, ist ein eigener Ladepark. Der Ladepunkt am
   Gebäude wird entfernt und der Standort neu angeschlossen (in Netz 4 einmal,
   Standort 1954800). Ist das gewollt?
   Befund: Das passt zu ding0, das nur Heim-Standorte auf Ebene 7 Gebäuden
   zuordnet. Standort 1954800 (5 × 11 kW) liegt nur deshalb auf Ebene 5, weil
   am selben Anschluss ein Street- und ein Work-Standort hängen (zusammen
   265 kW). Deutschlandweit wechseln etwa 79.000 Heim-Standorte von Ebene 7
   auf 6 oder 5.
6. **Ladepunkte ohne Schlüssel:** Ladepunkte im Netz ohne `source_id` und
   ohne `building_id` (z. B. aus anderen Importen) können nicht zugeordnet
   werden und werden als `removed` entfernt. Ist das gewollt?
   Befund: In Netz 4 und 5 gibt es keine solchen Ladepunkte. Busdepots aus
   ding0 haben eine eigene `source_id` und werden inzwischen nicht mehr
   entfernt (siehe Ablauf, Punkt 4).
7. **Ende der Ladevorgänge:** In `egon_ev_mit_lgv_trip` laufen `park_start`
   und `park_end` von 0 bis 35040. Ein Jahr in 15-Minuten-Schritten hat aber
   nur die Indizes 0 bis 35039. Ist `park_end` exklusiv, oder ist das ein
   Zeitschritt zu viel? Umgesetzt ist wie bei eGon
   `park_time = park_end - park_start + 1`.

## 9. LKW-Laden (HGV) für reGon-Szenarien

Neue Funktion `import_hgv_charging_from_regon(edisgo_obj, scenario, engine,
timeindex=None)` in `edisgo/io/electromobility_import.py`. HGV-Daten gibt es
nur für reGon2037 und reGon2045, nicht für status2024. Die ding0-Netze
(status2024) enthalten daher keine LKW-Ladepunkte, der Import ist rein
additiv.

Datenquellen (Schema `demand`):

| Tabelle | Verwendung |
|---|---|
| `egon_ev_hgv_charging_site` | Standorte des Netzes (`mv_grid_id`) mit Typ (`depot`, `highway`), Spannungsebene, `p_set_aggregated_mw`, Jahresenergie, Geometrie (EPSG:3035) |
| `egon_ev_hgv_profile` | normierte Stundenprofile (8.760 Werte, Summe 1) je Sektor |
| `egon_ev_hgv_charging_point`, `egon_ev_hgv_charging_event` | nicht verwendet |

Ablauf:

1. Jeder Standort wird ein Ladepunkt mit `p_set = p_set_aggregated_mw` und der
   Spannungsebene aus der Datenbank, angeschlossen mit
   `integrate_component_based_on_geolocation()`.
2. Standorte auf Ebene 3 und höher werden nicht importiert, Ebene 4 kommt an
   die MS-Station. So macht es eDisGo auch bei Generatoren (nur
   `voltage_level >= 4`), Wärmepumpen und Speichern (bis 20 MW).
3. Sektor `hpc` (wie Busdepots in ding0), `use_case` `hgv_depot` bzw.
   `hgv_highway`, `source_id` `hgv_charging_site_<site_id>`. Der Abgleich der
   PKW-Ladepunkte (Abschnitt 8) lässt diese Ladepunkte unverändert.
4. Feste Zeitreihe, nicht flexibel: Jahresenergie × Profil. Depots:
   `el_demand_N2/N3/N3S_mwh` mit `hgv_depot_n2/n3/n3s`. Autobahn:
   `el_demand_day/night_mwh` mit `hgv_highway_day/night`. Blindleistung 0.
   `apply_charging_strategy()` ändert diese Zeitreihen nicht.

Geprüft mit der Datenbank (Netze 37792 und 38957): Die Jahressumme der
Zeitreihe ist gleich der Energie in der Datenbank, die Spitze liegt bei jedem
Standort unter `p_set_aggregated_mw`.

Hinweise und offene Punkte:

- In unseren Testnetzen 4 und 5 gibt es keine LKW-Standorte. Live getestet
  mit den ding0-Netzen 38957 (6 Depots, Ebene 4 und 5) und 40283 (Autobahn,
  Ebene 3 bis 5) aus `status2024_regon_dev_29-11` (nicht im Repo):

  | Netz, Szenario | Standorte | Leistung | Anschlusskosten | Worst-Case-Lastfluss |
  |---|---|---|---|---|
  | 38957, reGon2037 | 6 (2 auf Ebene 4) | 28,0 MW | 413 kEUR, 4,6 km | konvergiert, v ≥ 0,66 |
  | 38957, reGon2045 | 5 (1 auf Ebene 3 weggelassen) | 17,8 MW | 180 kEUR, 2,3 km | konvergiert, v ≥ 0,66 |
  | 40283, reGon2037 | 2 Autobahn | 10,2 MW | 240 kEUR, 3,0 km | konvergiert, v ≥ 0,94 |
  | 40283, reGon2045 | 1 (1 auf Ebene 3 weggelassen) | 19,1 MW | 285 kEUR, 2,9 km | konvergiert, v ≥ 0,94 |

  Ebene 4 hängt jeweils an der MS-Station, Ebene 5 im MS-Netz.
- An Autobahnen ist `p_set_aggregated_mw` kleiner als die Summe der
  Ladepunkte (z. B. 2,09 statt 4,6 MW). Befund: In den getesteten Netzen ist
  es genau die Spitze der Zeitreihe (Tag- plus Nachtprofil), z. B. 5,586 MW.
  Bei Depots liegt die Spitze darunter. Dokumentiert ist das nicht.
- Deutschlandweit liegen in reGon2045 rund 5,4 von 21,3 GW LKW-Ladeleistung
  auf Ebene 3 und fehlen damit im Verteilnetz (reGon2037: rund 0,4 von
  12,5 GW). Einzelne Standorte wechseln zwischen den Szenarien von Ebene 4
  auf 3 (z. B. Standort 19979).
- Kein Abgleich bei wiederholtem Import: Ein zweiter Aufruf fügt die
  Standorte erneut hinzu.

## 10. Netzanschlusskosten

Neue Funktion `grid_connection_costs(edisgo_obj, buses_before)` in
`edisgo/flex_opt/costs.py`. Sie berechnet die Kosten der Leitungen, die beim
Anschluss neuer Anlagen neu gebaut werden, für alle Arten von Anlagen
(Ladepunkte, LKW, Wärmepumpen, Speicher, Generatoren):

```python
buses_before = edisgo.topology.buses_df.index
edisgo.import_heat_pumps(...)
costs = grid_connection_costs(edisgo, buses_before)
```

- Gezählt werden Leitungen, die an einem neuen Bus mit angeschlossener Anlage
  enden (die Stichleitung zur Anlage).
- Nicht gezählt werden die zwei Teilstücke, die entstehen, wenn eine
  bestehende Leitung für einen Abzweig aufgetrennt wird, denn dafür wird kein
  neues Kabel verlegt. (`results.equipment_changes` enthält diese Teilstücke,
  `grid_expansion_costs(without_generator_import=False)` zählt sie mit.)
- Anlagen, die an einem bestehenden Bus angeschlossen werden (z. B. am
  Gebäude), kosten nichts.
- Kosten wie beim Netzausbau aus `line_expansion_costs()`: Kabel inkl.
  Tiefbau je km aus der Config (`costs_cables`), Land oder Stadt je nach
  Bevölkerungsdichte des Netzgebiets.
- Ergebnis pro Leitung: `costs` (kEUR), `length` (km), `voltage_level`,
  `components`.
- Trafos werden beim Anschließen nicht neu gebaut und sind nicht enthalten.

## 11. Hinweis zur Netzverstärkung (reGon2037/2045)

Mit Netz 4 (40436), allen Wärmepumpen, Heimspeichern und Ladepunkten
konvergiert der Worst-Case-Lastfluss ohne Ausbau nicht.
`reinforce(catch_convergence_problems=True)` verstärkt das Netz, bricht aber
in der Schlussprüfung ab ("Maximum allowed voltage deviation of 10%
exceeded"): Ein Bus im NS-Netz 2233960000 liegt bei 0,899 pu.

Ursache (in eDisGo, nicht in den Importen): Bei der Verstärkung wird das
10-%-Band aufgeteilt (MS 1,5 %, Station 2 %, NS 6,5 %). Die 6,5 % im NS-Netz
werden ab der tatsächlichen Spannung der NS-Sammelschiene gerechnet. Im
NS-Lastfall ist das MS-Netz aber schon 2,5 % abgefallen (MS-Seite der
Station 0,9746 pu, Sammelschiene 0,9643 pu). 0,9643 − 0,065 = 0,8993 pu
erfüllt die Aufteilung, aber nicht die Schlussprüfung (≥ 0,9 pu).

Getestet:

| Variante | reGon2037 | reGon2045 |
|---|---|---|
| `reinforce()` zweimal aufrufen | Abbruch, gleicher Bus | nicht getestet |
| `split_voltage_band=False` | Abbruch, Überspannung an NS-Sammelschiene | nicht getestet |
| `lv_max_v_drop` = 6,0 % statt 6,5 % | OK, 17,2 Mio. €, v 0,907–1,030 | OK, 19,1 Mio. €, v 0,905–1,034 |

Lösung ohne Codeänderung, nur für das eigene EDisGo-Objekt:

```python
edisgo.config["grid_expansion_allowed_voltage_deviations"]["lv_max_v_drop"] = 0.06
edisgo.reinforce(catch_convergence_problems=True)
```

Ob 6,0 % fachlich passt, ist mit der Betreuung zu klären (Frage 10).

## Offene Punkte

- HGV: Ein zweiter Aufruf von `import_hgv_charging_from_regon()` fügt die
  Standorte doppelt ein (kein Abgleich, Abschnitt 9).

### Fragen an die Betreuung

Umgesetzt ist jeweils die genannte Variante, sie ist nicht fachlich bestätigt.

1. Heim-Ladepunkte pro Gebäude oder pro Ladeort zusammenfassen? (umgesetzt:
   pro Gebäude; Abschnitt 8, Frage 1)
2. Behaltene Anlagen, deren Spannungsebene durch mehr Leistung steigt:
   neu anschließen? (umgesetzt: bleiben am alten Anschluss, für Ladepunkte,
   Wärmepumpen und Heimspeicher; Abschnitt 3 und 8, Frage 4)
3. Ersatz durch einen anderen Typ am selben Ort: übernimmt die neue Anlage
   den alten Anschluss? (Abschnitt 4, Frage 1)
4. Welcher Radius gilt beim Abgleich über den Ort? (50 m; Abschnitt 4,
   Frage 2)
5. `park_end` geht bis 35040: exklusiv oder ein Zeitschritt zu viel?
   (Abschnitt 8, Frage 7)
6. LKW-Standorte auf Ebene 3 (in reGon2045 rund 25 % der LKW-Leistung) fehlen
   im Verteilnetz. Ist das so gewollt? (Abschnitt 9)
7. Wie entsteht `p_set_aggregated_mw` an Autobahnen? In den getesteten
   Netzen ist es genau die Spitze der Zeitreihe. (Abschnitt 9)
8. Heim-Standort, der die Spannungsebene wechselt, wird entfernt und neu
   angeschlossen: gewollt? (Abschnitt 8, Frage 5)
9. Werden die Netzanschlusskosten getrennt vom Netzausbau gebraucht?
   (`grid_connection_costs()`, Abschnitt 10)
10. Netzverstärkung: Ist es in Ordnung, den erlaubten Spannungsabfall im
    NS-Netz für reGon2037/2045 auf 6,0 % zu senken? (Abschnitt 11)
