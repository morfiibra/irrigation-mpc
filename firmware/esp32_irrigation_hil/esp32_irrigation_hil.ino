/*
 * Firmware HIL (Hardware-in-the-Loop) pour NodeMCU ESP-32S
 * Projet : Système intelligent d'irrigation multi-zones (ML + MPC) — EST Safi
 *
 * Rôle :
 *  - Acquisition de la température et de l'humidité de l'air via DHT22 (GPIO 4)
 *  - Lecture pulsée du capteur d'humidité du sol sur ADC1 (GPIO 34) avec alimentation
 *    commandée sur GPIO 25 (50 ms d'excitation, 10 échantillons moyennés) pour limiter
 *    la corrosion électrolytique des sondes résistives (compatible capacitif v1.2)
 *  - Commande sécurisée d'un relais 5V (GPIO 26, actif bas par défaut) pilotant une pompe DC
 *  - Chien de garde matériel non bloquant basé sur millis() limitant toute impulsion à 8000 ms
 *  - Protocole série JSON léger à 115200 bauds sans dépendance JSON externe
 */

#include <Arduino.h>
#include <DHT.h>

// --- Configuration matérielle (alignée sur configs/default_config.yaml) ---
#define DHT_PIN            4
#define DHT_TYPE           DHT22
#define SOIL_ADC_PIN       34     // Entrée analogique ADC1 (compatible Wi-Fi)
#define SOIL_POWER_PIN     25     // Alimentation pulsée de la sonde sol
#define RELAY_PIN          26     // Commande du module relais 5V
#define RELAY_ACTIVE_LOW   true   // true : LOW active le relais, HIGH le coupe

// --- Paramètres temporels et sécurité ---
const unsigned long SERIAL_BAUD          = 115200UL;
const unsigned long TELEMETRY_PERIOD_MS  = 2000UL;
const unsigned long HARD_WATCHDOG_MS     = 8000UL;  // Sécurité matérielle absolue (8 s max)
const unsigned long SOIL_WARMUP_MS       = 50UL;    // Stabilisation avant lecture ADC
const int           ADC_SAMPLES          = 10;      // Moyenne sur 10 lectures

DHT dht(DHT_PIN, DHT_TYPE);

// --- États internes non bloquants ---
bool pumpActive = false;
unsigned long pumpStartMs = 0UL;
unsigned long pumpDurationMs = 0UL;
unsigned long lastTelemetryMs = 0UL;

float lastValidTemp = 24.0f;
float lastValidRh   = 55.0f;
String rxBuffer     = "";

// Écrit l'état physique du relais en respectant la logique actif bas/haut
void setRelayHardware(bool turnOn) {
  if (RELAY_ACTIVE_LOW) {
    digitalWrite(RELAY_PIN, turnOn ? LOW : HIGH);
  } else {
    digitalWrite(RELAY_PIN, turnOn ? HIGH : LOW);
  }
}

void stopPump() {
  pumpActive = false;
  pumpDurationMs = 0UL;
  setRelayHardware(false);
}

void startPumpPulse(unsigned long requestedMs) {
  if (requestedMs == 0UL) {
    stopPump();
    return;
  }
  unsigned long safeDuration = requestedMs;
  if (safeDuration > HARD_WATCHDOG_MS) {
    safeDuration = HARD_WATCHDOG_MS;
  }
  unsigned long now = millis();
  if (!pumpActive) {
    pumpStartMs = now;
  }
  unsigned long elapsed = now - pumpStartMs;
  if (pumpActive && elapsed >= pumpDurationMs) {
    stopPump();
    return;
  }
  pumpDurationMs = elapsed + min(safeDuration, HARD_WATCHDOG_MS - elapsed);
  pumpActive = true;
  setRelayHardware(true);
}

// Lit l'ADC du sol avec excitation pulsée pour prévenir l'électrolyse
int readSoilRawPulsed() {
  digitalWrite(SOIL_POWER_PIN, HIGH);
  delay(SOIL_WARMUP_MS);

  long sum = 0;
  for (int i = 0; i < ADC_SAMPLES; ++i) {
    sum += analogRead(SOIL_ADC_PIN);
    delay(2);
  }

  digitalWrite(SOIL_POWER_PIN, LOW);
  return (int)(sum / ADC_SAMPLES);
}

// Envoie une trame JSON de télémétrie sur le port série
void sendTelemetry(bool isCalResponse) {
  float t = dht.readTemperature();
  float rh = dht.readHumidity();
  const char* statusStr = "OK";

  if (isnan(t) || isnan(rh)) {
    t = lastValidTemp;
    rh = lastValidRh;
    statusStr = "DHT_ERR";
  } else {
    lastValidTemp = t;
    lastValidRh = rh;
  }

  int soilRaw = readSoilRawPulsed();

  if (isCalResponse) {
    Serial.print("{\"cmd\":\"CAL\",\"T\":");
  } else {
    Serial.print("{\"T\":");
  }
  Serial.print(t, 2);
  Serial.print(",\"RH\":");
  Serial.print(rh, 2);
  Serial.print(",\"soil_raw\":");
  Serial.print(soilRaw);
  Serial.print(",\"pump_active\":");
  Serial.print(pumpActive ? 1 : 0);
  Serial.print(",\"status\":\"");
  Serial.print(statusStr);
  Serial.println("\"}");
}

// Extrait un entier associé à une clé JSON simple (ex: "action": 1) sans dépendance externe
bool extractJsonInt(const String& json, const char* key, long& outVal) {
  String pattern = String("\"") + key + "\"";
  int keyIdx = json.indexOf(pattern);
  if (keyIdx < 0) {
    return false;
  }
  int colonIdx = json.indexOf(':', keyIdx + pattern.length());
  if (colonIdx < 0) {
    return false;
  }
  int idx = colonIdx + 1;
  while (idx < (int)json.length() && (json[idx] == ' ' || json[idx] == '\t')) {
    idx++;
  }
  if (idx >= (int)json.length()) {
    return false;
  }
  int endIdx = idx;
  if (json[endIdx] == '-') {
    endIdx++;
  }
  while (endIdx < (int)json.length() && isDigit(json[endIdx])) {
    endIdx++;
  }
  if (endIdx == idx) {
    return false;
  }
  outVal = json.substring(idx, endIdx).toInt();
  return true;
}

// Traite une ligne JSON reçue depuis le pont Python HIL
void handleSerialCommand(const String& line) {
  String trimmed = line;
  trimmed.trim();
  if (trimmed.length() == 0) {
    return;
  }

  // Commande de calibration immédiate : {"cmd": "CAL"}
  if (trimmed.indexOf("\"CAL\"") >= 0) {
    sendTelemetry(true);
    return;
  }

  // Commande d'actionnement : {"action": 1, "pulse_ms": 4000}
  long actionVal = 0;
  long pulseMs = 0;
  if (extractJsonInt(trimmed, "action", actionVal)) {
    if (!extractJsonInt(trimmed, "pulse_ms", pulseMs)) {
      pulseMs = 0;
    }
    if (actionVal == 1 && pulseMs > 0) {
      startPumpPulse((unsigned long)pulseMs);
    } else {
      // Zone virtuelle (2, 3, 4) ou arrêt (0) : pompe physique impérativement coupée
      stopPump();
    }
    sendTelemetry(false);
    lastTelemetryMs = millis();
  }
}

void setup() {
  // Positionne d'abord l'état de repos du relais pour éviter un enclenchement transitoire au démarrage
  setRelayHardware(false);
  pinMode(RELAY_PIN, OUTPUT);
  setRelayHardware(false);

  pinMode(SOIL_POWER_PIN, OUTPUT);
  digitalWrite(SOIL_POWER_PIN, LOW);

  analogReadResolution(12); // Résolution 12 bits (0..4095) sur ESP-32S
  dht.begin();

  Serial.begin(SERIAL_BAUD);
  delay(200);
  lastTelemetryMs = millis();
  sendTelemetry(false);
}

void loop() {
  unsigned long now = millis();

  // Chien de garde matériel non bloquant : coupe la pompe même en cas de perte USB
  if (pumpActive && (unsigned long)(now - pumpStartMs) >= pumpDurationMs) {
    stopPump();
    sendTelemetry(false);
    lastTelemetryMs = now;
  }

  // Lecture asynchrone des commandes série terminées par '\n'
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\n') {
      handleSerialCommand(rxBuffer);
      rxBuffer = "";
      break;  // Revérifier le délai de coupure entre deux commandes.
    } else if (c != '\r') {
      if (rxBuffer.length() < 256) {
        rxBuffer += c;
      }
    }
  }

  // Diffusion périodique de la télémétrie toutes les 2000 ms
  now = millis();
  if ((unsigned long)(now - lastTelemetryMs) >= TELEMETRY_PERIOD_MS) {
    sendTelemetry(false);
    lastTelemetryMs = now;
  }
}
