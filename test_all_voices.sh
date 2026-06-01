#!/bin/bash

VOICES=("serena" "vivian" "uncle_fu" "ryan" "aiden" "ono_anna" "sohee" "eric" "dylan")
TEXT="Привет! Это тест голоса. Как звучит этот вариант?"

echo "Генерация примеров для всех голосов..."
echo ""

for voice in "${VOICES[@]}"; do
    echo "🎤 Генерирую: $voice"
    ./target/release/tts synth \
        --input "$TEXT" \
        --output "voice_sample_${voice}.wav" \
        --lang ru \
        --speaker "$voice" \
        --model-dir models/qwen3-tts-1.7b-customvoice-gguf \
        --codec-dir models/qwen3-tts-tokenizer \
        --device auto \
        --log-level warn 2>&1 | grep -E "(Duration|RTF)" || echo "   ✓ Готово"
done

echo ""
echo "✅ Все примеры сгенерированы!"
echo "Файлы: voice_sample_*.wav"
