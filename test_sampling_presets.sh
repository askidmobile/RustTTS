#!/bin/bash

TEXT="Привет! Это тест голоса. Как звучит этот вариант? Надеюсь, вам понравится результат."
SPEAKER="aiden"

echo "🎤 Генерация примеров с разными настройками sampling для голоса $SPEAKER"
echo ""

# Оригинальные настройки (по умолчанию)
echo "📊 Оригинальные настройки (temperature=0.9, top_k=50, top_p=1.0, rep_penalty=1.05)"
./target/release/tts synth \
    --input "$TEXT" \
    --output "aiden_original.wav" \
    --speaker "$SPEAKER" \
    --model-dir models/qwen3-tts-1.7b-customvoice-gguf \
    --codec-dir models/qwen3-tts-tokenizer \
    --device auto \
    --log-level warn 2>&1 | grep -E "(Duration|RTF)" || echo "   ✓ Готово"

# Ровный диктор (низкая temperature, низкий top_k)
echo "📊 Ровный диктор (temperature=0.3, top_k=5, top_p=0.5, rep_penalty=1.1)"
./target/release/tts synth \
    --input "$TEXT" \
    --output "aiden_flat_narrator.wav" \
    --speaker "$SPEAKER" \
    --temperature 0.3 \
    --top-k 5 \
    --top-p 0.5 \
    --repetition-penalty 1.1 \
    --model-dir models/qwen3-tts-1.7b-customvoice-gguf \
    --codec-dir models/qwen3-tts-tokenizer \
    --device auto \
    --log-level warn 2>&1 | grep -E "(Duration|RTF)" || echo "   ✓ Готово"

# Очень ровный (очень низкая temperature)
echo "📊 Очень ровный (temperature=0.1, top_k=3, top_p=0.3, rep_penalty=1.2)"
./target/release/tts synth \
    --input "$TEXT" \
    --output "aiden_very_flat.wav" \
    --speaker "$SPEAKER" \
    --temperature 0.1 \
    --top-k 3 \
    --top-p 0.3 \
    --repetition-penalty 1.2 \
    --model-dir models/qwen3-tts-1.7b-customvoice-gguf \
    --codec-dir models/qwen3-tts-tokenizer \
    --device auto \
    --log-level warn 2>&1 | grep -E "(Duration|RTF)" || echo "   ✓ Готово"

# Экспрессивный (высокая temperature)
echo "📊 Экспрессивный (temperature=1.2, top_k=100, top_p=0.95, rep_penalty=1.0)"
./target/release/tts synth \
    --input "$TEXT" \
    --output "aiden_expressive.wav" \
    --speaker "$SPEAKER" \
    --temperature 1.2 \
    --top-k 100 \
    --top-p 0.95 \
    --repetition-penalty 1.0 \
    --model-dir models/qwen3-tts-1.7b-customvoice-gguf \
    --codec-dir models/qwen3-tts-tokenizer \
    --device auto \
    --log-level warn 2>&1 | grep -E "(Duration|RTF)" || echo "   ✓ Готово"

# Greedy (temperature=0, детерминированный)
echo "📊 Greedy/Детерминированный (temperature=0.0, top_k=1, top_p=1.0, rep_penalty=1.0)"
./target/release/tts synth \
    --input "$TEXT" \
    --output "aiden_greedy.wav" \
    --speaker "$SPEAKER" \
    --temperature 0.0 \
    --top-k 1 \
    --top-p 1.0 \
    --repetition-penalty 1.0 \
    --model-dir models/qwen3-tts-1.7b-customvoice-gguf \
    --codec-dir models/qwen3-tts-tokenizer \
    --device auto \
    --log-level warn 2>&1 | grep -E "(Duration|RTF)" || echo "   ✓ Готово"

echo ""
echo "✅ Все примеры сгенерированы!"
echo ""
echo "📋 Файлы для сравнения:"
echo "   • aiden_original.wav      - Оригинальные настройки (много интонаций)"
echo "   • aiden_flat_narrator.wav - Ровный диктор (рекомендуется)"
echo "   • aiden_very_flat.wav     - Очень ровный (монотонный)"
echo "   • aiden_expressive.wav    - Экспрессивный (много эмоций)"
echo "   • aiden_greedy.wav        - Детерминированный (одинаковый результат каждый раз)"
