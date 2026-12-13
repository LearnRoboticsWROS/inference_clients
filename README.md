# BIG400 – ispezione bottiglie (Jetson Orin Nano)

Tre telecamere Hikrobot (lip, body, body_cl), modelli addestrati su Roboflow, PLC Delta
collegato in Modbus TCP. Il PLC chiede un'ispezione, la Jetson risponde OK / NOK per
ogni stazione.

Nel repository convivono due versioni:

| | v1 (tag `v1-legacy-baseline`) | v2 (branch `edge-v2`) |
|---|---|---|
| Avvio | `scripts/run_all_inference.sh` (tmux) | `scripts/v2.sh start` oppure systemd (`deploy/`) |
| Processi | 3 client + orchestratore + server Roboflow (Docker) | `big400.vision` + `big400.orchestrator` |
| Scambio interno | file in `/tmp` letti a polling | socket Unix a eventi, con numero di ciclo |
| Inferenza | HTTP verso il server Roboflow (CUDA) | TensorRT FP16 nel processo; server Roboflow come riserva |
| Configurazione | argomenti negli script | `config/big400.yaml` |

I file v1 non sono stati toccati e restano utilizzabili come riserva.
**Le due versioni non possono girare insieme** (stesse telecamere, stessa porta 5020).

## Misure: prima e dopo

Stessa Jetson, stesse telecamere, stessi modelli e stesse soglie. PLC simulato con
`tools/plc_sim.py`; v1 misurata il 7 dicembre 2026, v2 l'8 dicembre 2026.

| | v1 | v2 |
|---|---|---|
| Inferenza lip detection | 219 ms | 16,5 ms |
| Inferenza classificatore lip (per patch) | 358 ms | 55 ms |
| Inferenza body / body_cl | 154 ms | 14,4 ms / 13,7 ms |
| Frame ispezionati per ciclo, tre stazioni insieme | 2–13 | lip 42–43, body 36–41, body_cl 37–41 |
| START → READY, finestre attuali (3,5 s lip, 3,0 s body) | mediana 3296 ms, massimo 4047 ms | mediana 3471 ms, massimo 3537 ms |
| Cicli finiti in timeout | 2 su 12 (i primi dopo l'avvio) | 0 su 15 |
| Risultati attribuiti al ciclo sbagliato dopo un timeout | sì | no (numero di ciclo) |
| Dall'avvio a "tutto pronto" | prima chiamata 4–10 s per modello | 4–6 s in totale |
| Memoria | circa 4,5 GB (server con 4 modelli), swap in uso | 1,1 GB (processo visione) |
| Risposta con visione ferma | timeout dopo 4 s | 1 ms, ERR_CODE=3 |

Il tempo START → READY della v2 coincide con la finestra più lunga (`window_s` di lip): la
risposta parte a fine finestra, salvo difetto confermato prima. Con finestre di 1,5 s su tutte
le stazioni il ciclo misurato è 1463 ms (massimo 1473 ms) con 16–20 frame per stazione, cioè
più frame di quanti la v1 ne ispezionava in 3,5 s. Quanto accorciare dipende dal tempo di
rotazione della bottiglia: si cambia `window_s` in `config/big400.yaml`.

Su immagini registrate di difetti lip reali, la cascata detection + classificatore conferma il
NOK e risponde al PLC in circa 0,9 s (110 ms per frame con candidati).

Uguaglianza delle risposte tra motori TensorRT e server Roboflow, sulle stesse immagini
(`tools/parity_test.py check`):

| Modello | Immagini | Risultato |
|---|---|---|
| lip detection | 11 | 295 box abbinati, differenza media di confidenza 0,001, nessun box sopra 0,40 perso o aggiunto |
| classificatore lip | 18 | differenza media di P(NOK) 0,0014, massima 0,0047, nessuna decisione cambiata |
| body | 11 | 13 box su 13, differenza media 0,002 |
| body_cl | 11 | 26 box su 26, differenza media 0,003 |

### Verificato e non verificato

Verificato sulla macchina: tre telecamere reali con i quattro motori TensorRT, handshake Modbus
completo con il simulatore, guasti simulati (`tests/test_stack.py`), riserva via server Roboflow,
avvio e arresto con `scripts/v2.sh`.

Non ancora verificato:

- **PLC reale**: provato solo il simulatore, su una porta privata. Il PLC non ha mai parlato con la v2.
- **Bottiglie in linea**: le telecamere inquadravano la macchina ferma.
- **Scrittura su S3 dalla v2**: le credenziali AWS sono valide, ma nelle prove l'upload era
  disattivato per non sporcare il bucket. Per provarlo: `force_upload: true` in una stazione
  di `config/big400.yaml`, un ciclo, poi rimettere `false`.
- **Avvio automatico con systemd**: i file sono in `deploy/`, l'installazione richiede `sudo`.

## Architettura v2

```
PLC Delta ──Modbus TCP :5020──▶ big400.orchestrator      sempre attivo, nessuna dipendenza da GPU/telecamere
                                   │  socket Unix /tmp/big400/vision.sock
                                   ▼  trigger(ciclo) ▲ risultato(ciclo, stazione)
                                big400.vision
                                   ├─ thread stazione lip      camera DA7488439
                                   ├─ thread stazione body     camera DA7572735
                                   ├─ thread stazione body_cl  camera DA7572725
                                   ├─ thread GPU               un'inferenza alla volta, in ordine di arrivo
                                   └─ thread uploader          JPEG + S3, con coda su disco
```

- **Orchestratore** (`big400/orchestrator.py`): stesso handshake di `orchestrator_modbus_deamon_hr.py`
  sui registri 40001–40009. START e ACK sono rilevati all'arrivo della scrittura del PLC.
  Risultati, READY, BUSY ed ERROR sono pubblicati con una sola scrittura.
- **Visione** (`big400/vision.py`, `stations.py`): ogni stazione ha una scadenza rigida
  (`window_s`): la risposta parte al più tardi a fine finestra. Con un difetto confermato
  la risposta parte subito.
- **Telecamere** (`camera.py`): selezionate per numero di serie; viene sempre ispezionato
  il frame più recente.
- **Modelli** (`models.py`): `backend: tensorrt` oppure `backend: roboflow_http`, scelta
  per modello nel file di configurazione.
- **Upload** (`uploader.py`): le immagini dei difetti vanno su S3 in un thread separato.
  Se la rete manca restano in `~/big400_spool` e partono appena torna. Stesso bucket,
  stessi percorsi e tag della v1.

## Uso quotidiano

```bash
scripts/v2.sh start      # avvia visione + orchestratore
scripts/v2.sh status     # stato e ultimi cicli
scripts/v2.sh logs       # log in tempo reale
scripts/v2.sh stop
```

Log in `~/big400_logs/`: `vision.log`, `orchestrator.log`, `cycles.jsonl` (una riga per ciclo:
tempo, esito e frame ispezionati per stazione).

Vista dal vivo (ultimo frame ispezionato per stazione, con box): `.venv/bin/python tools/viewer.py`.
Il servizio non apre finestre; il viewer si può aprire e chiudere quando si vuole.

Avvio automatico all'accensione e riavvio in caso di blocco, senza sudo: `deploy/install_user.sh`
(servizi systemd dell'utente: visione, orchestratore, console; per tornare indietro: `deploy/install_user.sh remove`).
Dopo l'installazione `scripts/v2.sh start|stop|restart|status|console` comanda questi servizi.
In alternativa, come servizi di sistema: `sudo deploy/install_systemd.sh` (mai tutti e due insieme).

Ritorno alla v1: `scripts/v2.sh stop`, `docker start inference-server`, poi
`scripts/run_all_inference.sh`.

## Console: cattura, inferenza manuale, validazione, etichette

`scripts/v2.sh start` avvia anche la console: una pagina web su `http://<jetson>:8080`, usabile dal
monitor della Jetson o da un PC in rete. La console è solo un cliente del servizio visione: un trigger
del PLC ha sempre la precedenza e fermarla non cambia nulla per il PLC.

| Scheda | Cosa fa | Dove salva |
|---|---|---|
| Production (scheda di apertura) | per l'operatore: le foto della bottiglia mentre viene ispezionata, con i riquadri (rosso = difetto, giallo = guardato e giudicato buono), la risposta OK / NOK e i contatori. Le foto sono scritte dal servizio visione a bassa priorità (`preview.live_fps`, 0 = spento) | contatori in `~/big400_data/production_count.json`; le foto solo in memoria (`/dev/shm/big400/prod_<stazione>.jpg`) |
| Cattura foto | anteprima della telecamera, `spazio` = una foto | `~/big400_data/capture/<data>/`, solo in locale |
| Inferenza manuale | `spazio` = una finestra di ispezione senza PLC; tabella con i difetti di ogni foto | `~/big400_data/cycles/<data>/<ora>_m<n>/<stazione>/` (foto raw + `annotated/`), solo in locale |
| Validazione | ogni ciclo del PLC con la risposta del sistema; l'operatore indica se la bottiglia è difettata o buona e disegna i box | sessione in `~/big400_data/sessions/`, etichette in `~/big400_data/dataset/` e su S3 |
| Report | matrice di confusione e limiti di confidenza di una sessione | – |

Uso della scheda Validazione: dare un nome alla sessione, indicare se si stanno passando bottiglie
difettate o buone (vale per tutti i cicli seguenti, si cambia con `D` / `G`), far partire i cicli dal
PLC. Un ciclo sbagliato compare in rosso: lo si seleziona, si scorrono le foto (`←` `→`), si disegna
il box sul difetto e si salva (`S`); per un falso positivo si salva la foto "senza difetti" (`N`).
`X` annulla un ciclo fatto per errore.

Le etichette sono già nel formato che Roboflow importa:

    ~/big400_data/dataset/lip_det/labeled/   immagine + XML Pascal VOC   -> progetto di detection
    ~/big400_data/dataset/lip_det/null/      immagini senza difetti      -> stesso progetto, come "null"
    ~/big400_data/dataset/lip_cla/NOK|OK/    ritagli 224x224             -> progetto di classificazione
    ~/big400_data/dataset/labels.jsonl       sessione, bottiglia, ciclo e foto di ogni etichetta

e vengono copiate su `s3://<bucket>/<sito>/dataset/` (dal PC: `aws s3 sync s3://<bucket>/nice/dataset ./dataset`).
Le immagini sono quelle che vede il modello (zona ritagliata), come quelle già caricate dalla produzione.

I frame di ogni ciclo del PLC vengono registrati su disco (`record:` in `config/big400.yaml`, circa
30 MB per ciclo per il lip). Restano gli ultimi 200 cicli, più tutti quelli di una sessione.

**Validazione manuale (un fotogramma alla volta).** Con una sessione aperta, `spazio` (o *Inspect one
frame*) ispeziona UN solo fotogramma della bottiglia messa in posizione a mano, senza PLC: stesso codice
e stessi modelli di un fotogramma del ciclo automatico, quindi stesso risultato e stesso tempo (mostrato
in ms accanto al risultato). Ogni fotogramma è una riga della sessione: `A` accetta la risposta del
sistema, `D`/`G` la correggono, un'etichetta salvata (box o "no defect") imposta anche la verità.
*Bottle no.* e `B` (bottiglia successiva) raggruppano i fotogrammi della stessa bottiglia: il report
riporta i numeri per fotogramma e per bottiglia.

**Copie su S3 a richiesta** (pulsanti *Upload*), tutte sotto `s3://<bucket>/<sito>/`:
`capture/<data>/` (foto di Capture), `manual/<data>/<prova>/` (foto raw, annotate e tabella di una
inferenza manuale), `validation/<sessione>/` (registro, report, foto dei cicli sbagliati e di tutti i
fotogrammi singoli). `dataset/` e i NOK di produzione (`lip/`, `body/`, `body_cl/`) restano automatici.

Numeri di una sessione da terminale: `.venv-edge/bin/python -m big400.report ~/big400_data/sessions/<nome>.jsonl`

## Configurazione

Tutto in `config/big400.yaml` (soglie, finestre, seriali telecamere, modelli, S3).
Dopo una modifica: `scripts/v2.sh restart`. La chiave Roboflow sta in `config/secrets.env`,
che non è tracciato da git (modello in `config/secrets.env.example`).

Elenco telecamere viste dall'SDK: `.venv-edge/bin/python -m big400.camera`.

## Registri Modbus

Mappa originale, invariata:

| Registro | Nome | Verso | Valori |
|---|---|---|---|
| 40001 | START | PLC → Jetson | 1 = avvia ciclo (azzerato dalla Jetson) |
| 40002 | ACK | PLC → Jetson | 1 = risultati letti |
| 40003 | BUSY | Jetson → PLC | 1 = ciclo in corso |
| 40004 | READY | Jetson → PLC | 1 = risultati validi |
| 40005 | ERROR | Jetson → PLC | 1 = almeno un risultato non valido |
| 40006 | LIP | Jetson → PLC | 0 = sconosciuto, 1 = OK, 2 = NOK |
| 40007 | BODY | Jetson → PLC | come sopra |
| 40008 | BODY_CL | Jetson → PLC | come sopra |
| 40009 | ERR_CODE | Jetson → PLC | 0 nessuno, 2 timeout, 3 visione/telecamera, 4 inferenza |

Estensione v2 (facoltativa, il programma PLC attuale funziona senza):

| Registro | Nome | Significato |
|---|---|---|
| 40010 | HEARTBEAT | cresce ogni 100 ms: se si ferma, la Jetson non è viva |
| 40011 | SYS_STATUS | bit0 visione collegata, bit1 lip pronta, bit2 body pronta, bit3 body_cl pronta, bit4 tutto pronto |
| 40012 | CYCLE_COUNT | cicli eseguiti dall'avvio |
| 40013 | CYCLE_ID_IN | PLC → Jetson: numero bottiglia/ciclo, scritto prima di START |
| 40014 | CYCLE_ID_ECHO | copia di 40013, pubblicata con i risultati |
| 40015 | LAST_CYCLE_MS | tempo START → READY dell'ultimo ciclo |
| 40016–40018 | FRAMES | frame ispezionati da lip, body, body_cl |
| 40019–40021 | CODE | dettaglio per stazione: 1 OK, 2 NOK, 3 timeout, 4 telecamera, 5 inferenza, 6 non pronta, 7 visione scollegata |
| 40022 | PROTOCOL_VERSION | 2 |

Definizioni in `big400/protocol.py`.

## Cosa succede in caso di guasto

| Situazione | Risposta al PLC |
|---|---|
| Servizio visione fermo | subito ERROR=1, ERR_CODE=3, risultati 0 |
| Telecamera che non dà frame | risultato 0 per quella stazione, ERR_CODE=3; riapertura automatica |
| Inferenza in errore o troppo lenta | risultato 0, ERR_CODE=4; mai OK |
| Risposta di una stazione oltre il timeout | scartata; non può finire sul ciclo dopo |
| Rete assente | nessun effetto sul ciclo; immagini in coda su disco |

Un risultato 0 non è un OK: **il PLC deve trattare 0 come bottiglia da non riempire.**

## Aggiornare un modello

Dopo un nuovo training su Roboflow (esempio: lip detection versione 35):

```bash
scripts/v2.sh stop
set -a; source config/secrets.env; set +a
# 1. risposte di riferimento del server Roboflow su immagini reali (cartella di JPEG/PNG)
.venv-edge/bin/python tools/parity_test.py record --model lip_det --images <cartella>
# 2. motore TensorRT: prima scarica i pesi tramite il server, poi costruisce con il server fermo
#    (alcuni minuti e circa 3 GB di memoria: mai con il server Roboflow carico di modelli)
.venv-edge/bin/python tools/build_engine.py --name lip_det_da2vm_35 \
    --model-id big400-lip-insp-before-cleaning-da2vm/35 --download
docker stop inference-server
.venv-edge/bin/python tools/build_engine.py --name lip_det_da2vm_35 \
    --model-id big400-lip-insp-before-cleaning-da2vm/35
# 3. config/big400.yaml: models.lip_det.engine e model_id -> nuova versione
# 4. confronto motore / server
.venv-edge/bin/python tools/parity_test.py check --model lip_det
docker start inference-server
scripts/v2.sh start
```

Per `record` il modello in `config/big400.yaml` deve già puntare al nuovo `model_id`.
Tipi supportati dal backend TensorRT: RF-DETR, YOLO26 (detection), classificatori ViT/DINOv3.
Per qualsiasi altro tipo, o per provare subito un modello senza costruire il motore:
`backend: roboflow_http` in `config/big400.yaml` (richiede il container `inference-server` attivo).

Il nome del motore contiene la precisione, scelta da `build_engine.py`:

- `*.fp16.engine` per le detection.
- `*.mixed.engine` per i classificatori. Il classificatore lip (DINOv3) in FP16 puro cambiava
  8 decisioni su 18 rispetto al server; nel motore misto solo i prodotti di matrici sono in
  FP16 e il resto in FP32: stessa velocità (55 ms) e risposte uguali al server.

Non mettere mai in produzione un motore senza `parity_test.py check` superato.

Il classificatore lip è molto sensibile a variazioni minime dell'immagine: un livello di grigio
di differenza su un pixel su dieci sposta P(NOK) fino a 0,24. È un limite del modello, non
della conversione; vale la pena tenerne conto nel prossimo training (patch a 224 px nativi
invece che ingrandite a 640 px, più dati vicino alla soglia).

Il container `inference-server` serve solo alla v1, a `parity_test.py record`, al download dei
pesi e ai modelli con `backend: roboflow_http`. Con la v2 in produzione su TensorRT si può
fermare (`docker stop inference-server`) per liberare memoria.

## Strumenti

| Comando | A cosa serve |
|---|---|
| `tools/plc_sim.py --port 5020 --cycles 20` | fa la parte del PLC e misura START → READY |
| `tests/test_stack.py` | prova l'intero stack con telecamere e modelli simulati |
| `tools/parity_test.py` | confronta motore TensorRT e server Roboflow |
| `tools/build_engine.py` | costruisce un motore TensorRT da un modello Roboflow |
| `tools/viewer.py` | vista dal vivo |

Ambiente Python: `.venv-edge` (numpy, opencv-headless, pymodbus 2.5.3, boto3, pyyaml, onnx,
più il collegamento a `tensorrt` di sistema). Per ricrearlo: `scripts/setup_venv_edge.sh`.
