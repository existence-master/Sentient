// Recording a conversation over WS /ws/capture?node_token= (docs/NODES.md section 6.1). It becomes a meeting with a
// transcript and notes in Sentient. Started and stopped only by the button here; Sentient can end it, never start it.
#pragma once
#include <stdbool.h>

void capture_init(const char *host, int port, const char *cert_pem);

void capture_toggle(void); // returns at once; a task connects, records and beeps
bool capture_active(void); // from the tap that starts it until the microphone is off again
