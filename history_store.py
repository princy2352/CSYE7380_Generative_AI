"""Saved conversations: one JSON file per chat in data/history/ (git-ignored)."""
from __future__ import annotations

import json
import os
import re
import uuid
from datetime import datetime, timedelta
from pathlib import Path

# LYNCH_HISTORY_DIR lets the tests write somewhere else
HISTORY_DIR = Path(os.environ.get('LYNCH_HISTORY_DIR') or Path(__file__).parent / 'data' / 'history')
_ID = re.compile(r'^[0-9a-f]{32}$')


def new_id() -> str:
    return uuid.uuid4().hex


def _path(chat_id: str) -> Path | None:
    return HISTORY_DIR / f'{chat_id}.json' if _ID.match(chat_id or '') else None


def save(chat_id: str, messages: list[dict]) -> None:
    p = _path(chat_id)
    users = [m for m in messages if m.get('role') == 'user']
    if p is None or not users:
        return
    first = users[0]['content'].strip().replace('\n', ' ')
    title = first[:60] + ('…' if len(first) > 60 else '')
    created = datetime.now().isoformat(timespec='seconds')
    if p.exists():
        try:
            created = json.loads(p.read_text(encoding='utf-8')).get('createdAt', created)
        except (OSError, ValueError):
            pass
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({'id': chat_id, 'title': title, 'createdAt': created,
                             'updatedAt': datetime.now().isoformat(timespec='seconds'),
                             'messages': messages}, ensure_ascii=False, default=str),
                 encoding='utf-8')


def load(chat_id: str) -> dict | None:
    p = _path(chat_id)
    if p is None or not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def delete(chat_id: str) -> None:
    p = _path(chat_id)
    if p is not None and p.exists():
        p.unlink()


def list_chats(query: str = '') -> list[dict]:
    """Newest first; `query` filters on title and message text."""
    if not HISTORY_DIR.exists():
        return []
    out, q = [], query.lower().strip()
    for p in HISTORY_DIR.glob('*.json'):
        try:
            d = json.loads(p.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        n = sum(m.get('role') == 'user' for m in d.get('messages', []))
        if q and q not in d.get('title', '').lower() and not any(
                q in str(m.get('content', '')).lower() for m in d.get('messages', [])):
            continue
        out.append({'id': d['id'], 'title': d.get('title') or 'Untitled',
                    'updatedAt': d.get('updatedAt', ''), 'questions': n})
    return sorted(out, key=lambda c: c['updatedAt'], reverse=True)


def bucket(iso: str) -> str:
    """Today / Yesterday / Previous 7 days / Previous 30 days / Older."""
    try:
        d = datetime.fromisoformat(iso)
    except (TypeError, ValueError):
        return 'Older'
    today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    if d >= today:
        return 'Today'
    if d >= today - timedelta(days=1):
        return 'Yesterday'
    if d >= today - timedelta(days=7):
        return 'Previous 7 days'
    if d >= today - timedelta(days=30):
        return 'Previous 30 days'
    return 'Older'


BUCKETS = ['Today', 'Yesterday', 'Previous 7 days', 'Previous 30 days', 'Older']


def grouped(chats: list[dict]) -> list[tuple[str, list[dict]]]:
    groups: dict[str, list[dict]] = {}
    for c in chats:
        groups.setdefault(bucket(c['updatedAt']), []).append(c)
    return [(b, groups[b]) for b in BUCKETS if b in groups]
