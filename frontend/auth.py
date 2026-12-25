"""Вход: один аккаунт оператора и один клиента. В accounts.json хранятся только хеши паролей."""
import hashlib
import hmac
import json
import secrets
import time
from pathlib import Path

ACCOUNTS = Path(__file__).with_name('accounts.json')
ROUNDS = 200_000
TTL = 12 * 3600
_tokens = {}  # токен → (роль, срок действия); после перезапуска нужно войти снова


def hash_password(password, salt):
    return hashlib.pbkdf2_hmac('sha256', password.encode(), bytes.fromhex(salt), ROUNDS).hex()


def login(name, password):
    """Возвращает (роль, токен) либо None."""
    accounts = json.loads(ACCOUNTS.read_text(encoding='utf-8'))
    account = accounts.get(str(name).strip().lower())
    salt = account['salt'] if account else '00' * 16
    # Хеш считаем и для неизвестного логина, чтобы время ответа его не выдавало.
    matches = hmac.compare_digest(hash_password(str(password), salt), account['hash'] if account else '0' * 64)
    if not account or not matches:
        return None
    token = secrets.token_urlsafe(32)
    _tokens[token] = (account['role'], time.time() + TTL)
    return account['role'], token


def role_of(token):
    role, expires = _tokens.get(token, (None, 0))
    if expires < time.time():
        _tokens.pop(token, None)
        return None
    return role


def logout(token):
    _tokens.pop(token, None)


if __name__ == '__main__':
    # Новый пароль: python frontend/auth.py, результат вставить в accounts.json
    from getpass import getpass
    new_salt = secrets.token_hex(16)
    print(json.dumps({'salt': new_salt, 'hash': hash_password(getpass('Новый пароль: '), new_salt)}))
