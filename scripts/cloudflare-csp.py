"""Synchronize only the named response-header rule, preserving the zone ruleset."""
import http.client
import json
import os
from pathlib import Path
import re
import sys

PHASE = 'http_response_headers_transform'
REF = 'ragengine_csp'
HEADER = 'content-security-policy'


def request(method, path, payload=None):
    conn = http.client.HTTPSConnection('api.cloudflare.com', timeout=20)
    try:
        conn.request(method, f"/client/v4/zones/{os.environ['CF_ZONE']}/rulesets/{path}",
                     json.dumps(payload) if payload else None,
                     {'Authorization': 'Bearer ' + os.environ['CF_TOKEN'],
                      'Content-Type': 'application/json'})
        response = conn.getresponse()
        data = json.loads(response.read())
        if response.status >= 400 or not data.get('success'):
            codes = [e.get('code') for e in data.get('errors', [])]
            raise RuntimeError(f'Cloudflare {method} returned {response.status}, codes {codes}')
        return data['result']
    finally:
        conn.close()


def sync(policy, apply):
    ruleset = request('GET', f'phases/{PHASE}/entrypoint')
    desired = {
        'ref': REF, 'description': 'RAG Engine Content Security Policy',
        'expression': '(http.host in {"ragengine.dev" "www.ragengine.dev"} and http.response.code eq 200 and not starts_with(http.request.uri.path, "/cdn-cgi/"))',
        'action': 'rewrite', 'enabled': True,
        'action_parameters': {'headers': {HEADER: {'operation': 'set', 'value': policy}}},
    }
    current = None
    for rule in ruleset['rules']:
        headers = {key.lower() for key in rule.get('action_parameters', {}).get('headers', {})}
        if rule.get('ref') == REF:
            if current or headers != {HEADER} or rule['action'] != 'rewrite':
                raise RuntimeError('Unexpected CSP rule structure. Review in Cloudflare.')
            current = rule
        elif HEADER in headers:
            raise RuntimeError('Another rule manages CSP. Review before changing it.')
    if current and all(current.get(k) == v for k, v in desired.items()):
        print('CSP already matches')
        return
    method = 'PATCH' if current else 'POST'
    print(f'{method} dedicated CSP rule; apply={apply}')
    if apply:
        path = ruleset['id'] + '/rules'
        request(method, path + '/' + current['id'] if current else path, desired)


if __name__ == '__main__':
    for key in ('CF_ZONE', 'CF_TOKEN'):
        os.environ[key] = os.environ.get(key, '').strip()
        if not os.environ[key]:
            sys.exit(f'Missing {key} in GitHub Actions secrets')
    if not re.fullmatch('[0-9a-f]{32}', os.environ['CF_ZONE']) or not os.environ['CF_TOKEN']:
        sys.exit('Missing Cloudflare token or invalid Zone ID')
    policy = (Path(os.environ['RUNNER_TEMP']) / 'csp.txt').read_text().strip()
    sync(policy + "; frame-ancestors 'self'", sys.argv[1] == 'apply')
