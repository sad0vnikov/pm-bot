# Telegram-бот для проектных документов

Бот обновляет Markdown-документы, требования и чеклисты в GitHub. Один проект
может быть привязан к нескольким Telegram-группам. У каждой группы один проект.
Участники видят результаты только в группе и теме, где возник запрос.

## Подготовка

- Установите Python 3.12 или новее и Poetry 2.
- Создайте бота у BotFather. Для анализа обычных сообщений отключите Privacy
  Mode через `/setprivacy`. Если бот уже в группе, удалите и добавьте его заново.
- Создайте GitHub App с разрешением Contents — Read and write. Установите
  приложение только в нужные репозитории и сохраните его приватный ключ.
  У каждого проекта должна быть существующая ветка, в которую GitHub разрешает
  приложению писать.
- Создайте ключ OpenAI API и выберите модель с поддержкой Structured Outputs.
  Привязывайте группы и документы, материалы которых можно отправлять в
  OpenAI и показывать всем участникам соответствующей группы.
- Определите числовой Telegram ID оператора проектов и @username пользователя
  для привязки чатов. Эти роли можно назначить одному человеку.

[Telegram Bots FAQ](https://core.telegram.org/bots/faq#what-messages-will-my-bot-get) ·
[Аутентификация GitHub App](https://docs.github.com/en/apps/creating-github-apps/authenticating-with-a-github-app/authenticating-as-a-github-app-installation) ·
[Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs)

## Локальный запуск

Из каталога проекта выполните команды ниже. Заполните `.env` по образцу
`.env.example`. Для локального запуска укажите `PM_BOT_DATABASE=bot.sqlite3`
и абсолютный путь к приватному ключу в `GITHUB_APP_PRIVATE_KEY_FILE`.

    cp .env.example .env
    chmod 600 .env
    poetry install
    poetry run pm-bot --check-config
    poetry run pm-bot

Сервис читает окружение процесса и файл `.env`. Запускайте один экземпляр бота
на токен. Для long polling у бота не должно быть активного webhook.

## Подключение проекта

1. Оператор с Telegram ID из `PROJECT_OPERATOR_ID` пишет боту в личку.

       /project_create demo owner/repo bot-docs
       /project_file_add demo docs/requirements.md
       /project_file_add demo docs/checklist.md

   Команда /project_file_remove demo docs/checklist.md убирает путь из списка
   разрешённых. Бот может создать разрешённый Markdown-файл, которого ещё нет в
   ветке. Файлы должны быть в UTF-8. Лимит на файл — 64 КиБ, на одну правку — 192 КиБ.

2. Пользователь с логином из `BIND_ADMIN_USERNAME` выполняет /bind demo в
   целевой группе. Настройка принимает один Telegram-логин с начальным @
   или без него. Если логин изменился, обновите настройку и перезапустите
   сервис. Пустое значение отключает /bind и /unbind.

3. Любой участник группы с обычным Telegram-аккаунтом может написать
   /update Уточни требования к поиску или ответить командой /update на
   сообщение с решением. Подойдёт и обращение по @username бота с текстом
   просьбы. Бот пришлёт ссылку на коммит. Чтобы получить копии изменённых
   файлов, выполните `/resend <id>` из сообщения бота в той же теме.

4. После минуты тишины либо пяти минут активного обсуждения бот может
   прислать .diff с предложением. Нажмите ✅, чтобы принять предложение,
   или ❌, чтобы отклонить. Также можно ответить /approve на сообщение с .diff
   или отправить /approve <id> либо /reject <id>. Предложение действует
   в исходной теме в течение 24 часов. Бот обновит подпись к .diff и уберёт
   кнопки. После принятия бот добавит в подпись ссылку на коммит и команду
   `/resend <id>` для получения изменённых файлов.

Команда /unbind снимает привязку всей группы, удаляет её сохранённый контекст
и закрывает предложения. Чтобы перенести группу, после /unbind выполните
/bind с именем нового проекта.

## Запуск на Linux

Разместите проект в /opt/pm-bot. Создайте системного пользователя и группу
pm-bot, установите зависимости в локальное виртуальное окружение и подготовьте
конфигурацию.

    cd /opt/pm-bot
    POETRY_VIRTUALENVS_IN_PROJECT=true poetry install --only main

Разместите защищённый файл с переменными из `.env.example` по пути
`/etc/pm-bot/bot.env`. GitHub App key сохраните в `/etc/pm-bot/github-app.pem`
с правами на чтение для группы pm-bot. Для PM_BOT_DATABASE используйте
`/var/lib/pm-bot/bot.sqlite3`. Systemd создаст этот каталог при запуске.

    sudo install -m 644 deploy/pm-bot.service /etc/systemd/system/pm-bot.service
    sudo systemctl daemon-reload
    sudo systemctl enable --now pm-bot
    sudo journalctl -u pm-bot -f

Признак запуска — сообщение `PM bot started` в журнале. В тестовой группе и
ветке проверьте `/update`, подтверждение предложения и получение файлов по
`/resend <id>`. При неопределённом результате записи `/resend <id>` сверит
историю GitHub.

## Проверки

    poetry run ruff check .
    poetry run ruff format --check .
    poetry run mypy src tests
    poetry run pytest --cov=pm_bot

Локальные тесты используют подмены внешних сервисов. Для проверки реальных
интеграций нужны тестовая Telegram-группа, репозиторий с установленным
GitHub App и ключ OpenAI API.
