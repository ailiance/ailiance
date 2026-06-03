# SchGen — vLLM reasoning-field fallback

Date : 2026-06-03
Service : `ailiance-gateway.service` (electron-server, FastAPI `:9300`)
Handler : `src/gateway/schgen/handler.py`
Backend : vLLM `gpt-oss-20b` + `schgen` LoRA, KXKM `:18890` (tunnel
`electron-server:8002`)
Alias public : `ailiance-schgen-kicad`

## Symptômes

Bench iact-bench du 2026-06-03 sur le domaine `kicad-sch` :

| Modèle              | Score | Fail rate |
|---------------------|-------|-----------|
| SchGen LoRA (vLLM)  | 0.867 | **17 % (1/6)**  |
| Gemma-4-E4B (réf.)  | 0.500 | 0 %       |

Le fail rate de 17 % se manifestait par des réponses HTTP 502 de la
gateway avec `code: "llm_empty_response"`, alors que le worker vLLM
répondait bien en 200.

## Cause

Le serveur vLLM `gpt-oss-20b` (version utilisée le 2026-06-03) renvoie
**intermittemment** une enveloppe OpenAI-compat de la forme :

```json
{
  "choices": [{
    "message": {
      "role": "assistant",
      "content": null,
      "reasoning": "<|channel|>final<|message|>```python\nfrom modules.kicad_sch_interface import *\n...```<|end|>"
    }
  }]
}
```

C'est-à-dire que **toute la sortie** (DSL Python utilisable) atterrit
dans `message.reasoning` et non dans `message.content`. Le bug est
intermittent (~1/6 requêtes observées). Cause amont probable : reasoning
mode `medium` par défaut qui scinde la génération en
analysis/final-channels mal sérialisés.

Le handler SchGen ne lisait que `message.content` et levait
`SchGenError("llm_empty_response", ...)` → 502.

## Correctif

PR : `fix/schgen-reasoning-fallback-2026-06-03` (branche), commit XX.

3 changements dans `src/gateway/schgen/handler.py` :

1. **Réduction de la probabilité** — `_llm_call` ajoute
   `reasoning_effort: "low"` au body OpenAI-compat. vLLM accepte ce
   champ et raccourcit la phase reasoning ; le DSL atterrit plus
   souvent dans `content`.

2. **Fallback transparent** — nouveau helper `_pick_message_text(msg)`
   qui retourne `(text, used_fallback)` :
   - si `message.content` est non-vide → l'utiliser ;
   - sinon, tester `message.reasoning` puis `message.reasoning_content` ;
   - sinon, retourner `""` (le pipeline lèvera `llm_empty_response`
     comme avant).

3. **Observabilité** — quand le fallback est utilisé, le handler
   logge un WARN structuré :

   ```
   schgen.reasoning_field_fallback
       req_id=…
       reasoning_field_fallback=true
       content_len=0
       reasoning_len=NNN
   ```

   Permet de mesurer le taux résiduel via Loki/journalctl :

   ```bash
   ssh electron-server "journalctl -u ailiance-gateway --since '1h ago' \
       | grep -c 'schgen.reasoning_field_fallback'"
   ```

## Backport prod

```bash
# 1. Backup
ssh electron-server "sudo cp /home/electron/ailiance/src/gateway/schgen/handler.py \
    /home/electron/ailiance/src/gateway/schgen/handler.py.bak-pre-reasoning-fallback-20260603"

# 2. Patch (rsync depuis grosmac, branche fix/schgen-reasoning-fallback-2026-06-03)
rsync -av src/gateway/schgen/handler.py \
    electron-server:/tmp/handler.py.new
ssh electron-server "sudo cp /tmp/handler.py.new /home/electron/ailiance/src/gateway/schgen/handler.py"

# 3. Restart
ssh electron-server "sudo systemctl restart ailiance-gateway && \
    sudo systemctl status --no-pager ailiance-gateway | head -10"

# 4. Smoke
curl -s http://gateway.ailiance.fr/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"ailiance-schgen-kicad","messages":[{"role":"user","content":"10K pullup R1 between VCC and SDA"}]}' \
    | jq '.choices[0].message.content[:80], .ailiance.trace.schgen_llm_ms'
```

## Mesures pre/post

Bench `iact-bench` domaine `kicad-sch`, 10 prompts variés
(R/C/LED/regulator/MCU/connector/divider/pullup/bypass/decoupling),
endpoint `https://gateway.ailiance.fr/v1/chat/completions`.

| Métrique             | Pre (2026-06-03 matin) | Post (objectif) |
|----------------------|------------------------|-----------------|
| Fail rate (HTTP 5xx) | 17 % (1/6)             | < 5 %           |
| Score moyen          | 0.867                  | ≥ 0.85          |
| WARN fallback rate   | n/a                    | < 30 %          |

Si fail rate post > 10 %, capturer
`journalctl -u ailiance-gateway -n 500` et revenir sur la branche.

## Rollback

```bash
ssh electron-server "sudo cp \
    /home/electron/ailiance/src/gateway/schgen/handler.py.bak-pre-reasoning-fallback-20260603 \
    /home/electron/ailiance/src/gateway/schgen/handler.py && \
    sudo systemctl restart ailiance-gateway"
```
