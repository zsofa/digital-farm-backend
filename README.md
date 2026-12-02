# Digitális Farm – Backend

A Digitális Farm mezőgazdasági döntéstámogató alkalmazás Flask-alapú backendje.

A rendszer felhasználók, gazdaságok, parcellák és termesztési tervek kezelését, időjárási forgatókönyvekhez tartozó hozambecslést és környezeti mutatók számítását támogatja.

Frontend: [digital-farm-frontend](https://github.com/zsofa/digital-farm-frontend)

## Fő funkciók

- Felhasználói regisztráció és JWT-alapú bejelentkezés.
- Gazdaságok és parcellák kezelése.
- Parcella-geometriák tárolása és vármegyei besorolása.
- SoilGrids-talajadatok kiolvasása a parcella területére.
- Felhasználói talajmérések kezelése és ellenőrzése.
- Több termesztési terv létrehozása ugyanahhoz a parcellához.
- Búza-, árpa- és kukoricahozam becslése.
- Három időjárási forgatókönyv összehasonlítása.
- Szimulációs eredmények és bemeneti adatok tárolása.
- Nitrogén-, talajállapot- és kibocsátási mutatók számítása.
- Gazdaságszintű fenntarthatósági összesítések.

## Technológiák

| Terület | Technológia |
|---|---|
| Backend | Python, Flask |
| Hitelesítés | Flask-JWT-Extended |
| Frontendkapcsolat | Flask-CORS |
| Adatbázis | PostgreSQL, PostGIS |
| Adatbázis-kapcsolat | Psycopg 3 |
| Adatfeldolgozás | pandas, NumPy |
| Gépi tanulás | XGBoost, scikit-learn |
| Modellmentés | joblib |
| Térinformatika | GeoPandas, Shapely, PyProj |
| Raszterfeldolgozás | Rasterio |
| WCS-adatletöltés | OWSLib |
| Tesztelés | pytest |

## Projektfelépítés

| Útvonal | Feladat |
|---|---|
| `app.py` | Flask-alkalmazás, JWT, CORS és útvonalak regisztrálása |
| `routes/` | HTTP-végpontok és kéréskezelés |
| `services/` | Üzleti logika és adatkezelési műveletek |
| `services/sustainability/` | Környezeti mutatók számításai és állandói |
| `db/` | Adatbázis-kapcsolat |
| `database/create/` | Sémák és táblák létrehozásához tartozó SQL-fájlok |
| `database/transform/` | Adatátalakító SQL-fájlok |
| `ml/scenarios/` | Modellbetöltés, bemeneti változók és időjárási forgatókönyvek |
| `ml/training/` | Tanítóadatok betöltése, modellfelépítés és tanítás |
| `ml/models/` | Verziózott modellek és metaadatok |
| `scripts/` | Adatletöltési, importálási és előfeldolgozási szkriptek |
| `data/` | Helyi forrásadatok és feldolgozott állományok |
| `diagnostics/` | Diagnosztikai és ellenőrző szkriptek |
| `diagnostics/results/` | Diagnosztikai eredmények |
| `tests/unit/` | Egységtesztek |
| `tests/integration/` | Integrációs tesztek |
| `archive/` | Korábbi megoldások és kísérletek |

Az `archive/` tartalma nem szükséges az alkalmazás normál indításához.

## Helyi telepítés

### 1. Repository klónozása

```bash
git clone https://github.com/zsofa/digital-farm-backend.git
cd digital-farm-backend
```

A további parancsokat a repository gyökérkönyvtárából futtasd.

### 2. Virtuális környezet

```bash
python -m venv .venv
```

Aktiválás Windows PowerShellben:

```powershell
.\.venv\Scripts\Activate.ps1
```

Aktiválás Linuxon vagy macOS-en:

```bash
source .venv/bin/activate
```

### 3. Python-csomagok

A repository jelenleg nem tartalmaz verziózott függőségi jegyzéket, például `requirements.txt` vagy `pyproject.toml` fájlt.

A backend és az adatfeldolgozó modulok közvetlen függőségei:

```bash
python -m pip install Flask Flask-Cors Flask-JWT-Extended python-dotenv "psycopg[binary]" pandas numpy scikit-learn xgboost joblib geopandas shapely pyproj rasterio OWSLib
```

A tesztek futtatásához:

```bash
python -m pip install pytest
```

Ez a csomaglista nem rögzít reprodukálható környezetet. A mentett modellhez tartozó `metadata.json` tartalmazza a tanításkor használt Python- és ML-csomagverziókat. A modell betöltéséhez ezekkel kompatibilis környezet szükséges.

### 4. Környezeti változók

Hozz létre egy `.env` fájlt a repository gyökerében:

```dotenv
DB_HOST=localhost
DB_PORT=5432
DB_NAME=digital_farm
DB_USER=postgres
DB_PSW=replace_with_your_database_password

JWT_SECRET_KEY=replace_with_a_long_random_secret
```

A változók jelentése:

| Változó | Jelentés |
|---|---|
| `DB_HOST` | PostgreSQL-kiszolgáló címe |
| `DB_PORT` | PostgreSQL-port |
| `DB_NAME` | Adatbázis neve |
| `DB_USER` | Adatbázis-felhasználó |
| `DB_PSW` | Adatbázis-jelszó |
| `JWT_SECRET_KEY` | JWT-tokenek aláírásához használt titok |

A `.env` fájl helyi konfiguráció; ne kerüljön verziókezelésbe.

## Adatbázis

A backend előkészített PostgreSQL-adatbázist használ, PostGIS-bővítménnyel.

A céladatbázisban engedélyezni kell a PostGIS-t:

```sql
CREATE EXTENSION IF NOT EXISTS postgis;
```

### Sémák

| Séma | Tartalom |
|---|---|
| `app` | Felhasználók, gazdaságok, parcellák, tervek és szimulációk |
| `raw` | Importált forrásadatok |
| `processed` | Egységesített hozam-, időjárási, talaj- és területi adatok |
| `ml` | Gépi tanulási adatkészlet |

Az alkalmazás fő táblái:

- `app.user`
- `app.farm`
- `app.parcel`
- `app.parcel_soil`
- `app.parcel_season`
- `app.yield_simulation`
- `app.yield_simulation_scenario`

A futás és az adatfeldolgozás szempontjából fontos további táblák:

- `processed.county_boundary`
- `processed.crop_production`
- `processed.soil`
- `processed.weather_seasonal`
- `processed.weather_expected`
- `processed.recent_yield`
- `ml.training_dataset`

A táblalétrehozó fájlok a `database/create/` könyvtárban találhatók. A fájl elhelyezése önmagában nem határozza meg a létrehozott tábla sémáját: például a `database/create/app/create_county_boundary.sql` a `processed.county_boundary` táblát hozza létre.

A backend indítása nem hozza létre és nem tölti fel automatikusan az adatbázist.

### Adatbázis előkészítése

Meglévő környezet átvételéhez a projekthez tartozó adatbázismentés visszaállítása használható.

Új adatbázis felépítésénél:

1. Hozd létre az adatbázist és engedélyezd a PostGIS-bővítményt.
2. Hozd létre a szükséges sémákat.
3. Futtasd a táblalétrehozó SQL-fájlokat a külső kulcsok függőségi sorrendjében.
4. Töltsd be a vármegyehatárokat és a forrásadatokat.
5. Állítsd elő a feldolgozott adatokat.
6. Tanításhoz állítsd össze az ML-adatkészletet is.

A `database/create/` nem automatikus migrációs rendszer. Egyes SQL-fájlok `DROP TABLE`, egyes importszkriptek törlési műveleteket tartalmaznak, ezért meglévő adatbázison csak a tartalmuk ellenőrzése után futtasd őket.

## Helyi adatfájlok

A teljes működéshez a kód mellett helyi adatállományok is szükségesek. Ezek nem mind szerepelnek a repositoryban.

### Vármegyehatárok

A földrajzi import és a SoilGrids-letöltés ezt a fájlt használja:

```text
data/raw/geography/NUTS_RG_01M_2024_4326.geojson
```

### SoilGrids-raszterek

A parcellák talajadatainak kiolvasásához szükséges könyvtár:

```text
data/raw/soilgrids/
```

Elvárt fájlok:

```text
phh2o_0-5cm_mean.tif
phh2o_5-15cm_mean.tif
phh2o_15-30cm_mean.tif
soc_0-5cm_mean.tif
soc_5-15cm_mean.tif
soc_15-30cm_mean.tif
clay_0-5cm_mean.tif
clay_5-15cm_mean.tif
clay_15-30cm_mean.tif
```

A backend a parcella geometriájára kiolvasott rétegértékekből vastagsággal súlyozott, 0–30 cm-es talajértékeket számít.

### Adatforrások

- KSH: vármegyei növénytermesztési adatok.
- HungaroMet: rácspontos időjárási adatok.
- ISRIC SoilGrids: talaj-pH, szervesszén- és agyagtartalom.
- Eurostat GISCO: NUTS területi határok.

A `scripts/` könyvtár tartalmazza többek között:

| Szkript | Feladat |
|---|---|
| `import_county_boundaries.py` | Vármegyehatárok importálása |
| `import_ksh_crop_production.py` | KSH növénytermesztési adatok betöltése |
| `create_gridpoint_county_mapping.py` | Időjárási rácspontok vármegyékhez rendelése |
| `import_hungaromet_weather_seasonal.py` | Szezonális időjárási adatok előállítása |
| `download_soilgrids.py` | SoilGrids-raszterek letöltése |
| `import_soilgrids.py` | Vármegyei talajértékek előállítása |
| `create_recent_yield.py` | Korábbi hozamátlagok előállítása |
| `create_expected_weather.py` | Várható időjárási adatok előállítása |

A szkriptek meghatározott fájlneveket és bemeneti formátumokat várnak. Ezeket futtatás előtt ellenőrizd az adott szkriptben.

## Indítás

```bash
python app.py
```

Alapértelmezett helyi cím:

```text
http://127.0.0.1:5000
```

Állapotellenőrzés:

```bash
curl http://127.0.0.1:5000/api/health
```

Várt válasz:

```json
{
  "status": "ok"
}
```

A health végpont az API elérhetőségét jelzi; nem ellenőrzi az adatbázis, a modell vagy a raszterfájlok rendelkezésre állását.

Az `app.py` közvetlen futtatása fejlesztői módban indítja a Flask-kiszolgálót.

## Frontendkapcsolat és hitelesítés

Az engedélyezett frontend-origin jelenleg:

```text
http://localhost:4200
```

Ezt az `app.py` CORS-beállítása tartalmazza.

Bejelentkezés után a védett végpontokhoz a kapott tokent az alábbi fejlécben kell elküldeni:

```http
Authorization: Bearer <access_token>
```

Az access token érvényességi ideje egy óra.

A felhasználóhoz kötött műveleteknél a backend ellenőrzi az érintett gazdasághoz, parcellához, tervhez vagy szimulációhoz való hozzáférést.

## API-végpontok

Az alábbi útvonalak az API fő műveleteit foglalják össze. Az `{id}` jelöléseket tényleges azonosítóval kell helyettesíteni.

| Metódus | Útvonal | Feladat |
|---|---|---|
| GET | `/api/health` | API-állapot |
| POST | `/api/auth/register` | Regisztráció |
| POST | `/api/auth/login` | Bejelentkezés |
| POST | `/api/auth/email-availability` | E-mail-cím elérhetőségének ellenőrzése |
| GET | `/api/auth/me` | Hitelesített felhasználó azonosítója |
| GET, POST | `/api/farms` | Gazdaságok listázása és létrehozása |
| GET, PUT, DELETE | `/api/farms/{farm_id}` | Gazdaság kezelése |
| GET, POST | `/api/farms/{farm_id}/parcels` | Parcellák listázása és létrehozása |
| GET, PUT, DELETE | `/api/parcels/{parcel_id}` | Parcella kezelése |
| PATCH | `/api/parcels/{parcel_id}/status` | Parcella státuszának módosítása |
| GET, POST, DELETE | `/api/parcels/{parcel_id}/soil` | Talajadatok lekérése és saját mérések kezelése |
| GET | `/api/crop-seasons/next` | Következő termesztési időszak |
| GET, POST | `/api/parcels/{parcel_id}/seasons` | Termesztési tervek listázása és létrehozása |
| GET, PUT, DELETE | `/api/parcel-seasons/{parcel_season_id}` | Termesztési terv kezelése |
| GET, POST | `/api/yield-simulations/parcel-seasons/{parcel_season_id}` | Szimulációk lekérése és indítása |
| GET | `/api/yield-simulations/{simulation_id}` | Szimuláció részletei |
| GET | `/api/sustainability/parcel-seasons/{parcel_season_id}` | Terv környezeti mutatói |
| POST | `/api/sustainability/farms/{farm_id}/calculate` | Gazdaságszintű összesítés |

A kérésmezők és válaszok részletes kezelése a `routes/` és `services/` fájljaiban található.

## Hozambecslés

A backend előre betanított XGBoost-modellt használ.

Támogatott növényazonosítók:

- `wheat`
- `barley`
- `maize`

A modell bemenetei:

| Változó | Jelentés |
|---|---|
| `crop` | Növény |
| `soil_ph` | Talaj-pH |
| `soil_soc_g_kg` | Szervesszén-tartalom, g/kg |
| `soil_clay_pct` | Agyagtartalom, % |
| `season_temperature_c` | Szezonális átlaghőmérséklet, °C |
| `season_precipitation_mm` | Szezonális csapadékösszeg, mm |
| `recent_yield_mean_t_ha` | Öt korábbi rendelkezésre álló vármegyei termésátlag átlaga, t/ha |

A szimuláció három forgatókönyvre készít becslést:

- `dry_hot`
- `expected`
- `wet_cool`

A forgatókönyvek történeti időjárási adatokból készülnek. Nem meteorológiai előrejelzések és nem kalibrált predikciós intervallumok.

A kimenet a becsült termésátlag `t/ha` egységben, illetve megadott terület esetén a teljes becsült termésmennyiség tonnában.

A műtrágyázás, géphasználat, művelési stratégia és öntözés nem közvetlen bemeneti változója ennek a hozammodellnek.

### Aktív modell

Az alkalmazás által használt modell útvonalát az alábbi fájl `MODEL_FILE` változója rögzíti:

```text
ml/scenarios/scenario_service.py
```

Jelenlegi modell:

```text
ml/models/scenario_xgboost_v2/20260929T191958104775Z/scenario_xgboost_v2.joblib
```

A verziókönyvtárban található `metadata.json` tartalmazza a modell paramétereit, a tanítási időszakot és a környezet verzióadatait.

### Újratanítás

Előkészített adatbázissal:

```bash
python -m ml.training.train_scenario_xgboost
```

A tanítószkript:

- ellenőrzi a 2005–2025 közötti adatkészletet;
- 19 vármegyét, 3 növényt és 1197 rekordot vár;
- rögzített hiperparaméterekkel tanít;
- új verziókönyvtárba menti a modellt és a metaadatokat;
- visszatöltéssel ellenőrzi a mentett modellt.

A tanításhoz a `ml.training_dataset` rekordjaihoz a `processed.weather_seasonal` tényleges történeti időjárási adatai kapcsolódnak.

Az újratanítás nem végez hiperparaméter-hangolást vagy független tesztértékelést, és nem aktiválja automatikusan az új modellt.

Az alkalmazás átállításához a `MODEL_FILE` útvonalát kell módosítani, majd a backendet újraindítani.

## Talajadatok és környezeti mutatók

A saját talajmérések megadása esetén a backend ellenőrzi a pH, a szervesszén-tartalom és az agyagtartalom értékét.

A saját értékek legfeljebb 15%-kal térhetnek el a tárolt SoilGrids-referenciaértéktől. Ez alkalmazásszintű validációs szabály.

A környezeti számítások fő moduljai:

- `services/sustainability/nitrogen_calculator.py`
- `services/sustainability/soil_calculator.py`
- `services/sustainability/ghg_calculator.py`
- `services/sustainability/sustainability_calculator.py`

A szimulációk a felhasznált talajadatokat, modellverziót és parcellarevíziót is rögzítik. Ez támogatja a korábbi eredmények állapotának ellenőrzését a bemenetek módosítása után.

## Tesztelés

Egységtesztek:

```bash
python -m pytest tests/unit -q
```

Integrációs tesztek:

```bash
python -m pytest tests/integration -q
```

Az összes automatizált teszt:

```bash
python -m pytest tests -q
```

Egyetlen tesztfájl futtatása:

```bash
python -m pytest tests/integration/routes/test_auth_routes.py -q
```

A tesztek több helyen mockolt adatbázis- és szolgáltatásfüggőségeket használnak. A sikeres tesztfuttatás önmagában nem helyettesíti a teljes alkalmazás ellenőrzését valódi adatbázissal, modellállománnyal és SoilGrids-raszterekkel.

A `diagnostics/` és `diagnostics/manual/` szkriptjei külön futtatható ellenőrzések. Használatukhoz az adott vizsgálatnak megfelelő adatok és azonosítók szükségesek.

## Gyakori indítási problémák

| Hiba | Ellenőrzés |
|---|---|
| Adatbázis-kapcsolati hiba | PostgreSQL futása és a `.env` `DB_*` változói |
| Hiányzó tábla vagy séma | A megfelelő SQL-fájlok futtatása és az adatbázis előkészítése |
| Hiányzó modellállomány | A `MODEL_FILE` útvonala és a fájl megléte |
| Modellbetöltési hiba | A `metadata.json` szerinti csomagverziók kompatibilitása |
| Hiányzó SoilGrids-adat | A kilenc elvárt `.tif` fájl és földrajzi lefedettségük |
| Nincs vármegyei találat | A parcella geometriája és a `processed.county_boundary` tartalma |
| Nincs elegendő hozamelőzmény | Legalább öt korábbi használható vármegyei hozamrekord |
| Frontend CORS-hiba | A frontend origin egyezése az `app.py` beállításával |
| Lejárt vagy hiányzó token | Új bejelentkezés és az Authorization fejléc ellenőrzése |

## Alkalmazhatóság

A rendszer termesztési tervek és feltételes időjárási forgatókönyvek összehasonlítására készült.

A modell vármegyei termésátlagokon tanult. Parcellaszinten a helyi talajadatokkal ad becslést, de a vármegyei teszteredmények nem igazolják önmagukban a parcellaszintű pontosságot.

A környezeti mutatók becslések és részleges indikátorok. Értelmezésüknél figyelembe kell venni a felhasznált bemeneteket, referenciaadatokat és számítási feltételezéseket.