#include "capture.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "app_config.h"
#include "audio.h"
#include "caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "esp_websocket_client.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "node_client.h"
#include "voice.h"

static const char *TAG = "capture";

static char s_host[64];
static const char *s_cert;
static int s_port;

static volatile bool s_wanted;  // the user wants it recorded (the tap)
static volatile bool s_running; // the task still has the microphone or the socket
static volatile bool s_ready;   // the engine answered `recording`
static volatile bool s_ended;   // the engine ended or refused it
static char s_id[40];           // the conversation, to go on with it after a lost connection; empty before it began

static int16_t s_chunk[MIC_CHUNK_SAMPLES];

// A short tone, so the wearer hears that recording started or ended without looking anywhere.
static void beep(int hz, int ms) {
    int16_t tone[160];
    int total = AMP_DEFAULT_SAMPLE_RATE * ms / 1000;
    audio_play_begin(AMP_DEFAULT_SAMPLE_RATE);
    for (int done = 0; done < total; done += 160) {
        for (int i = 0; i < 160; i++) {
            tone[i] = (int16_t)(6000.0f * sinf(2.0f * (float)M_PI * hz * (done + i) / AMP_DEFAULT_SAMPLE_RATE));
        }
        audio_play_write((const uint8_t *)tone, sizeof(tone));
    }
    audio_play_end(1000);
}

static void on_ws_event(void *arg, esp_event_base_t base, int32_t event_id, void *event_data) {
    esp_websocket_event_data_t *d = (esp_websocket_event_data_t *)event_data;
    if (event_id == WEBSOCKET_EVENT_DISCONNECTED || event_id == WEBSOCKET_EVENT_CLOSED) {
        s_ready = false;
        return;
    }
    if (event_id != WEBSOCKET_EVENT_DATA || d->op_code != 0x01 || d->payload_offset != 0) return;
    // three short messages exist: {"type": "recording"|"stopped"|"error", ...}, with the type first
    char head[128];
    size_t n = d->data_len < (int)sizeof(head) - 1 ? (size_t)d->data_len : sizeof(head) - 1;
    memcpy(head, d->data_ptr, n);
    head[n] = '\0';
    if (strstr(head, "\"recording\"") != NULL) {
        const char *id = strstr(head, "\"id\": \"");
        if (id != NULL && sscanf(id + 7, "%39[0-9a-zA-Z-]", s_id) == 1) s_ready = true;
    } else if (strstr(head, "\"stopped\"") != NULL || strstr(head, "\"error\"") != NULL) {
        ESP_LOGI(TAG, "Sentient: %.*s", d->data_len, d->data_ptr);
        s_ended = true;
    }
}

static void close_socket(esp_websocket_client_handle_t client, bool stop) {
    if (client == NULL) return;
    if (stop && esp_websocket_client_is_connected(client)) {
        const char *msg = "{\"type\":\"stop\"}";
        esp_websocket_client_send_text(client, msg, strlen(msg), pdMS_TO_TICKS(WS_SEND_TIMEOUT_MS));
        for (int i = 0; i < 60 && !s_ended; i++) vTaskDelay(pdMS_TO_TICKS(50)); // `stopped`
        esp_websocket_client_close(client, pdMS_TO_TICKS(1000));
    }
    esp_websocket_client_destroy(client);
}

// Starts a conversation, or goes on with s_id. NULL when it couldn't, was ended, or the user tapped again meanwhile.
static esp_websocket_client_handle_t open_socket(void) {
    const char *token = node_client_token();
    if (token == NULL || token[0] == '\0') return NULL;
    char uri[320];
    snprintf(uri, sizeof(uri), "wss://%s:%d/ws/capture?node_token=%s%s%s", s_host, s_port, token, s_id[0] ? "&id=" : "", s_id);
    esp_websocket_client_config_t cfg = {
        .uri = uri, // copied by the client
        .cert_pem = s_cert,
        .skip_cert_common_name_check = true,
        .buffer_size = WS_BUFFER_SIZE,
        .task_stack = NODE_TASK_STACK,
        .disable_auto_reconnect = true,
        .network_timeout_ms = 10000,
    };
    s_ready = false;
    esp_websocket_client_handle_t client = esp_websocket_client_init(&cfg);
    if (client == NULL) return NULL;
    esp_websocket_register_events(client, WEBSOCKET_EVENT_ANY, on_ws_event, NULL);
    if (esp_websocket_client_start(client) == ESP_OK) {
        for (int i = 0; i < 100 && s_wanted && !s_ready && !s_ended; i++) vTaskDelay(pdMS_TO_TICKS(50));
        if (s_ready && s_wanted) return client;
    }
    // the engine may have begun without this side knowing: tell it, unless a lost conversation gets another try
    close_socket(client, !s_wanted || s_id[0] == '\0');
    return NULL;
}

static void capture_task(void *arg) {
    voice_close(); // one TLS session less, and the microphone has one reader
    esp_websocket_client_handle_t client = open_socket();
    bool began = client != NULL;
    if (began) {
        beep(660, 90);
        beep(990, 90);
        caps_show("Recording", "Tap to end.");
        audio_mic_start();
    }
    int64_t lost_us = 0;
    while (began && s_wanted && !s_ended) {
        size_t samples = audio_mic_read(s_chunk, 200);
        if (client != NULL && s_ready && esp_websocket_client_is_connected(client)) {
            lost_us = 0;
            if (samples > 0) {
                esp_websocket_client_send_bin(client, (const char *)s_chunk, samples * sizeof(int16_t),
                                              pdMS_TO_TICKS(WS_SEND_TIMEOUT_MS));
            }
            continue;
        }
        // The connection dropped. Sentient keeps the conversation open for CAPTURE_RESUME_MS.
        int64_t now = esp_timer_get_time();
        if (lost_us == 0) lost_us = now;
        if (now - lost_us > (int64_t)CAPTURE_RESUME_MS * 1000) break;
        close_socket(client, false);
        client = NULL;
        vTaskDelay(pdMS_TO_TICKS(1000));
        if (s_wanted) client = open_socket();
    }
    audio_mic_stop();
    close_socket(client, true);
    bool failed = !began && s_wanted; // else the user tapped again before it began
    beep(failed ? 220 : 660, failed ? 300 : 90);
    if (!failed) beep(440, 140);
    caps_show("Recording", began    ? "Ended. The notes appear in Sentient."
                           : failed ? "Couldn't start. Is Sentient running?"
                                    : "Ended before it began.");
    s_wanted = false;
    s_running = false;
    vTaskDelete(NULL);
}

void capture_init(const char *host, int port, const char *cert_pem) {
    strlcpy(s_host, host, sizeof(s_host));
    s_port = port;
    s_cert = cert_pem;
}

void capture_toggle(void) {
    if (s_running) {
        s_wanted = false;
        return;
    }
    s_wanted = s_running = true;
    s_ended = false;
    s_id[0] = '\0';
    if (xTaskCreate(capture_task, "capture", 6144, NULL, 6, NULL) != pdPASS) {
        ESP_LOGE(TAG, "no memory to record");
        s_wanted = s_running = false;
    }
}

bool capture_active(void) {
    return s_running;
}
