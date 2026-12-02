# 11. Hosting on your own server

The app is a static site: HTML, JavaScript, the ONNX models and the map data. It has no database and no server code, so any web server can host it. Vercel stays the main host. This page sets up a second copy on a VPS, for example a Frost Digital server, with a domain such as `afroviewz.frostds.com`.

Everything for this lives in [`deploy/vps/`](../deploy/vps) and [`.github/workflows/deploy-vps.yml`](../.github/workflows/deploy-vps.yml).

## What the server must do

The app runs the model in the browser, so the server only has to send files correctly:

| Requirement | Why |
|---|---|
| HTTPS | Browsers only allow the camera and GPS on secure pages. |
| `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: credentialless` on every response | Lets ONNX Runtime use several processor threads. Without them the app still works, but more slowly. |
| `application/wasm` for `.wasm` files | Browsers refuse WebAssembly served as anything else. |
| Long caching for `/models/`, `/ort/` and `/_next/static/` | Each phone downloads the 36 to 59 MB model once. |
| About 250 MB of disk | The built site with both models. |

Any small VPS is enough: 1 processor core and 1 GB of memory serves static files to hundreds of visitors.

## Option A: Docker and Caddy (simplest on a fresh server)

Caddy gets and renews the HTTPS certificate by itself.

1. Point the domain's DNS A record at the server's IP address.
2. On the server, install Docker, then:
   ```bash
   sudo mkdir -p /opt/afroviewz/site && sudo chown -R $USER /opt/afroviewz
   # copy deploy/vps/docker-compose.yml and deploy/vps/Caddyfile into /opt/afroviewz
   # edit the Caddyfile: replace afroviewz.example.com with your domain
   cd /opt/afroviewz && docker compose up -d
   ```
3. Deploy the site (below) with `VPS_PATH` set to `/opt/afroviewz/site`.

## Option B: nginx (when the server already runs nginx)

1. Copy `deploy/vps/nginx-afroviewz.conf` to `/etc/nginx/sites-available/afroviewz`, replace the domain, and enable it:
   ```bash
   sudo ln -s /etc/nginx/sites-available/afroviewz /etc/nginx/sites-enabled/
   sudo mkdir -p /var/www/afroviewz && sudo chown -R deploy:deploy /var/www
   sudo nginx -t && sudo systemctl reload nginx
   sudo certbot --nginx -d afroviewz.example.com
   ```
2. Deploy the site (below) with `VPS_PATH` set to `/var/www/afroviewz`.

The nginx file sends the same headers as `web/vercel.json`, so both copies behave the same.

## Deploying from GitHub

The `Deploy to VPS` workflow builds the site and copies it to the server over SSH. It switches the new copy in all at once, keeping the previous one as `<path>.prev` for a quick rollback. It does nothing until these repository secrets exist (Settings, Secrets and variables, Actions):

| Secret | Example |
|---|---|
| `VPS_HOST` | `203.0.113.10` |
| `VPS_USER` | `deploy`, a user that owns the site folder |
| `VPS_SSH_KEY` | the private half of a key made only for this, with the public half in that user's `~/.ssh/authorized_keys` |
| `VPS_PATH` | `/opt/afroviewz/site` or `/var/www/afroviewz` |
| `VPS_PORT` | optional, if SSH is not on port 22 |

Add the repository variable `VPS_URL` (for example `https://afroviewz.frostds.com`) and the workflow checks the headers after each deploy. After that, every push that changes `web/` updates both Vercel and the VPS. You can also run it by hand from the Actions tab.

To make the deploy key, on your own computer:
```bash
ssh-keygen -t ed25519 -f afroviewz_deploy -C "afroviewz deploy" -N ""
# put afroviewz_deploy.pub into ~deploy/.ssh/authorized_keys on the server
# paste the contents of afroviewz_deploy into the VPS_SSH_KEY secret, then delete the local copy
```

## Checking it

```bash
deploy/vps/check-headers.sh https://afroviewz.frostds.com
```
It should show `HTTP/2 200`, both cross origin headers, the model's size, and `application/wasm`. Then run the stress suite against the new address:
```bash
python tests/e2e/stress.py --url https://afroviewz.frostds.com --skip iphone:video
```

## Rolling back

On the server: `mv <path> <path>.bad && mv <path>.prev <path>`.

## What was not tested

These configs follow `web/vercel.json` header for header, but they were written without access to the server, so they have not been run on it yet. Run the check script and the stress suite once the server is up, before sharing its link.
