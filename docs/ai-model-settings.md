# Настройки генерации моделей

Настройки генерации хранятся в `ai_model_settings` по ключу `provider + model + channel`. Сейчас используются каналы `chat` (основной чат) и `fallback` (резерв текста — в Telegram и MAX; если строка `fallback` ещё не создана, используется fallback-чтение из `chat`). При инициализации создаётся строка активной модели, остальные строки создаются при первом редактировании. Старые поля `ai_config.max_output_tokens`, `ai_config.temperature` и `ai_config.deepseek_thinking_enabled` остаются для безопасного rollback и используются только для первичного заполнения scoped-настройки на legacy-базе. После появления scoped-строк новая модель получает собственные значения Auto, а не наследует старый глобальный override.

## Владение настройками

`Настройки ИИ` содержит активного провайдера, системные prompt-блоки, логи и вход в `Провайдеры и модели`. Max tokens, Temperature и Reasoning отображаются в карточке активной модели (Max tokens и Reasoning также доступны на экране `Резерв текста` для канала `fallback`). Карточка и picker строятся по capability registry для конкретной пары `provider + model`; Reasoning не является общим toggle OpenRouter и не является DeepSeek-only UI concept.

| Провайдер | Max tokens | Temperature | Reasoning |
| --- | --- | --- | --- |
| OpenAI | да, до 128 000, Auto без wire override | кроме gpt-5.6 | нет |
| Gemini | да, до 65 536, Auto без wire override | кроме Gemini 3.6/3.7 | нет |
| DeepSeek | да, до 393 216 (384K) во всех режимах, Auto без wire override | не действует при Auto/Low/High/Max | Auto/Выкл/Low/High/Max |
| Claude | да, обязательный `max_tokens` (128 000 для Sonnet 5 / Opus 5, 64 000 для Haiku 4.5); при `> 21 333` используется SSE streaming | только модели с sampling | нет |
| KIE | да, Auto без wire override (KIE использует свой default 4096); лимит по базовой модели | да | нет |
| OpenRouter | да, по curated model metadata (без скрытого clamp на wire) | по model-level contract | только reasoning-capable curated models |
| Perplexity | да, опционально для всех моделей и пресетов (до 128 000; 64 000 для Haiku 4.5), Auto без wire override | для прямых моделей | нет |
| Deepgram | не chat-параметр | не chat-параметр | нет |

## Legacy mapping

При первом создании scoped chat-настройки активной модели:

- `max_output_tokens = NULL` сохраняется как `NULL` и означает `Auto`;
- числовой `max_output_tokens` переносится как явный override;
- `deepseek_thinking_enabled = NULL` становится `Auto`;
- `TRUE` становится `High`;
- `FALSE` становится `Выкл`;
- legacy поля не удаляются и не перезаписываются.

При инициализации (`init_db`), чтении (`resolve_model_settings`) и получении записи (`get_or_create_model_settings`) сохранённые положительные значения `max_output_tokens` не уменьшаются и не перезаписываются автоматически по статическому снимку каталога. Для OpenRouter перед wire serialization сохранённое значение `max_tokens` также передаётся без скрытого обрезания (если оно превышает статический лимит каталога, пишется предупреждение в лог), чтобы штатная маршрутизация OpenRouter сама выбирала совместимые endpoints. Для остальных провайдеров при превышении жёсткого лимита модели (например, при переходе на модель с меньшим лимитом) на уровне wire применяется защитный clamp с предупреждением в лог без изменения записи в БД. Ввод в Admin валидируется против актуального лимита выбранной модели.

`Auto` не вычисляет внутренний лимит для отправки. Для провайдеров с обязательным output budget runtime использует их безопасный обязательный limit; для остальных поле не отправляется. Fallback-разговор разрешает настройки по фактической паре fallback provider/model.

Для DeepSeek Chat Completions `Auto` не добавляет thinking-параметры, `Выкл` отправляет `extra_body.thinking.type=disabled`, а `Low`, `High` и `Max` отправляют `reasoning_effort` вместе с `extra_body.thinking.type=enabled`. Это direct DeepSeek contract и он не переносится в OpenRouter.

## OpenRouter Reasoning

OpenRouter capability хранится в `OpenRouterModelSpec.reasoning`. В ней фиксируются документированные modes, наличие и значение `supported_efforts`, `mandatory`, default metadata, возможность отключения, поддержка temperature и `reasoning.exclude`. `supports_max_tokens` reasoning object не заявляется, если live metadata его не содержит; это отдельное поле от outer `max_tokens`. Model picker не проверяет имена с prefix heuristic.

Для подтверждённых curated моделей текущий набор такой:

| Модель | Режимы Admin | OpenRouter mapping |
| --- | --- | --- |
| `qwen/qwen3.7-plus` | `Auto / Выкл / Вкл` | `reasoning` с `enabled`; effort не используется |
| `qwen/qwen3.8-27b` | `Auto / Выкл / Low / Medium / Max` | `Low`, `Medium`, `Max → xhigh`, `Выкл → none` |
| `deepseek/deepseek-v4-flash` | `Auto / Выкл / High / Max` | `High`, `Max → xhigh`, `Выкл → none` |
| `deepseek/deepseek-v4-pro` | `Auto / Выкл / High / Max` | `High`, `Max → xhigh`, `Выкл → none` |
| `deepseek/deepseek-v4.1-flash` | `Auto / Выкл / Low / High / Max` | documented effort values; `Max → max` |
| `~deepseek/deepseek-flash-latest` | `Auto / Выкл / Low / High / Max` | rolling alias OpenRouter (актуальный DeepSeek Flash) |
| `~deepseek/deepseek-pro-latest` | `Auto / Выкл / Low / High / Max` | rolling alias OpenRouter (актуальный DeepSeek Pro) |

Для Qwen3.7 отсутствие ключа `supported_efforts` означает toggle-only contract. Это не эквивалентно JSON `supported_efforts: null`: verifier сохраняет presence и отмечает такой drift, не добавляя неподтверждённые effort-кнопки.

`Auto` означает отсутствие `reasoning` override. Explicit mode отправляет документированный OpenRouter `reasoning` object и `exclude: true`, чтобы reasoning trace не возвращался в ответ. Для explicit override добавляется `provider.require_parameters=true`; это гарантирует маршрутизацию только на endpoints, поддерживающие фактический request contract. Auto не включает reasoning-specific routing restriction.

`output_limit` curated-модели отражает максимальный подтверждённый `max_completion_tokens` среди активных совместимых endpoints OpenRouter (а не минимум по самому слабому endpoint). Согласно официальной документации OpenRouter Provider Selection, при передаче `max_tokens` в Chat Completions стандартная маршрутизация OpenRouter сама направляет запрос только на endpoints, поддерживающие ответ такой длины. Catalog verifier сравнивает отдельно `top_provider.max_completion_tokens`, максимальный маршрутизируемый лимит по активным совместимым endpoints (`endpoint_max_output_limit`, при этом для динамических alias `~*` разрешается `alias_target.slug`) и статический `output_limit` каталога; `endpoint_min_output_limit` сохраняется только как справочная диагностика.

Reasoning tokens входят в output budget. Ответ `finish_reason=length` с пустым content классифицируется как `output_budget_exhausted`, сохраняет только finish reason и безопасный usage summary и не запускает платный внутренний retry (для канала `fallback` выполняется не более 1 автоповтора по общей политике ретраев). `reasoning`, `reasoning_details` и аналогичные скрытые поля не попадают в user-facing text, историю, diagnostics или fallback prompt.

## Vision и STT

Capability registry также управляет выбором провайдера для audio, vision, image generation и image edit. Deepgram присутствует только в transcription picker. DeepSeek Flash (`deepseek-flash`) присутствует в vision picker; DeepSeek Pro туда не входит. Telegram и MAX используют один и тот же OpenAI-compatible image payload с inline `data:image/...;base64` только на время запроса. В AILog image data редактируется до сохранения.

Для аудио-транскрибации (STT) единый источник правил и официальных лимитов находится в `audio_transcription.py`:
- Скрытый fallback `KIE → OpenAI/Gemini` удалён. По умолчанию выполняется только выбранный `transcription_provider`. При необходимости в `Аудио → 🛡 Аудио резерв` (TG и MAX) можно явно включить резерв (`allow_transcription_fallback`, `transcription_fallback_provider`, `transcription_fallback_model`, канал `transcription_fallback`). Резерв запускается **только** на ошибке провайдера (не на пользовательских отказах), пропускается при совпадении с основным провайдером, отсутствии ключа, невалидной модели или несовместимости файла с официальными лимитами/форматами резерва; попытки связываются в `AILog` через `request_group_id` (`primary` / `fallback`).
- OpenAI: по умолчанию `gpt-transcribe` (`AIConfig.openai_transcription_model`), `whisper-1` остаётся доступной для выбора до даты отключения `2027-02-26`; лимит файла — 25 МБ.
- Gemini: `gemini-3.7-flash`, до 9.5 ч; если точный размер сериализованного inline JSON ≤ 20 МБ, аудио отправляется inline, иначе — через Gemini Files API (`/upload/v1beta/files`, до 2 ГБ, опрос `ACTIVE`, удаление в `finally`, аутентификация только заголовком `x-goog-api-key`).
- Deepgram: `nova-3` (по умолчанию, `language=multi`) и `nova-2` (`detect_language=true`); лимит файла — 2 ГБ, таймаут обработки — 600 с.
- KIE: `elevenlabs/speech-to-text` (OGG/OGA/Opus конвертируется в WAV 16 кГц mono через `ffmpeg` с таймаутом 120 с).
- Платформы: Telegram `getFile` до 20 МБ; MAX `audio` до 256 МБ и до 60 мин (точная длительность и контейнер проверяются через `ffprobe`, fail-closed). Все проверки (включение функции, онбординг, дисклеймер, подписка, лимиты, наличие ключа и валидность модели) выполняются до скачивания и транскрибации; `video` в MAX не попадает в обработчик голосовых.

API keys остаются в существующих per-bot `AIConfig` полях и маскируются в Admin. `AIModelSettings` не содержит ключей и не меняет secret storage.

В Telegram Admin ключи и карточки provider/model отображаются четырьмя рядами по две кнопки; восьмая карточка — Deepgram Nova-3 для транскрибации. Audio, Vision, генерация и редактирование изображений открывают отдельные capability-picker экраны, построенные из общего каталога. Старые callback-и циклического выбора оставлены только как безопасный redirect в picker.
