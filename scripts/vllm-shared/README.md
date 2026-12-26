# Sharing one vLLM server between products

The proxy gives each product its own key and its own limits, encrypts the traffic between machines, and
lets through three requests only: `GET /v1/models`, `POST /v1/chat/completions` and `POST /tokenize`, which
counts the tokens of a text. It needs nginx 1.30.9, vLLM 0.35.0 and Docker 28, or newer ones.

**So far it has run with a stand-in for vLLM only, not with a graphics card.**

## Set it up

**1. The folder with the keys** (`PROXY_CONFIG_DIR`), outside of this one:

| File | Contents |
|---|---|
| `products` | one line per product: `<name> <requests at once> <new requests per second> <addresses>` |
| `keys/<name>.key` | that product's key: 32 to 96 letters and digits (`openssl rand -hex 32`) |
| `upstream/key` | vLLM's own key, different from every product's key; never give it to a product |
| `tls/server.crt`, `tls/server.key` | certificate for the name the products use, signed by your authority |

The proxy runs as user 21101 and reads all of it. vLLM runs as user 2000 in group 0 and reads `upstream/key` only.
Give nobody else access. Run these lines in the folder, in a root shell (`sudo -i`), **now and after every change of a file**:

    chown -R 21101:21101 products keys tls && chmod 400 products keys/* tls/* && chmod 500 keys tls
    chown 21101:0 upstream upstream/key && chmod 550 upstream && chmod 440 upstream/key

**`getent passwd 21101 2000` must print nothing.** If a user of this machine has one of these numbers, that user could
read the keys: choose two free numbers and put them into the Compose file and the commands above.

Whoever may use Docker on this machine is an administrator in effect and can read every key.

**2. The settings.** Copy `.env.example` to `.env` and fill it in. In `docker-compose.yml`, replace both `PIN_ME` with
the digests of the images that you checked.

**3. Start it,** in this folder: `docker compose up -d`. A large model needs a while; the proxy starts when vLLM is
ready. The proxy doesn't start if a key is weak, missing or used twice, or if a certificate is missing:
`docker compose logs vllm-proxy` says what is wrong.

**4. The products.** On each product's server set:

    VLLM_API_BASE=https://<proxy name>:8443/v1
    VLLM_API_KEY=<that product's key>
    SSL_CERT_FILE=<your authority's certificate, plus the public ones if the server calls other sites>
    REQUESTS_CA_BUNDLE=<the same file>

Both replace the server's list of trusted authorities, they don't add to it.

A Theta server that used another address before takes the new one at its next start (from
0.16.46 on; an earlier one goes on with the old address and then refuses every request).

`/tokenize` isn't under `/v1`: its address is `https://<proxy name>:8443/tokenize`.

## Who can connect

`<addresses>` lists the IP addresses or ranges that the product's server connects from, separated by commas. The key
works from nowhere else: a stolen key is answered like a wrong one, and the log shows whose key it was and where it
came from.

Close port 8443 for everyone else too, because a caller without a key can still open connections. **`ufw` doesn't
do that:** ports that Docker opens go past it. Use your network's firewall, or Docker's own chain. For example, for
one product at 10.0.0.5, and at most 200 connections for each address:

    iptables -I DOCKER-USER -p tcp -m conntrack --ctorigdstport 8443 ! -s 10.0.0.5 -j DROP
    iptables -I DOCKER-USER -p tcp --syn -m conntrack --ctorigdstport 8443 -m connlimit --connlimit-above 200 -j DROP

Then try it from two other machines, one that may connect and one that may not. Some Docker setups (Docker Desktop,
or a userland proxy) hide the caller's real address, and then the product's own address is refused as well.

## Limits

Set "requests at once" above the number of runs the product may start together (two more is enough). A
request over the limit gets a 429. Theta tries twice more within ten seconds, and then the run fails. So this
protects the other products from a fault; it is not the way to queue work. Limit runs in the product itself. `/tokenize` has limits of its own:
two requests at once for each product, with at most 512 KB.

The proxy keeps up to 2 MB for each request at once in its temporary folder. If you allow more requests than fit, it
doesn't start and says how much it needs: raise `tmpfs`, and `mem_limit` by the same amount.

## Change something while it runs

Edit the files, set their owner and rights again (step 1), then run `docker compose exec vllm-proxy /proxy/reload.sh`
in this folder. It says "reloaded" when the change is in force. Replies in progress finish normally. If anything is
wrong the reload is refused and the proxy keeps its current setup.

- **Replace a key without a gap:** put the new one in `keys/<name>.next`, reload, change the product,
  then rename `.next` to `.key` and reload again.
- **Cut a product off:** remove its line from `products` and reload. Replies already running finish.
- **Renew the certificate:** replace both files and reload. Nothing warns you when it runs out, so watch the date:
  after it, every product refuses to connect.
- **Replace vLLM's own key:** put the new one into `upstream/key`, run `docker compose restart vllm`, and reload when
  vLLM is ready. In between, every request is refused.
- **vLLM stopped or replaced:** nothing to do. The proxy answers 503 until vLLM is back. Its health check only says
  that the proxy itself runs.

## What the log holds

The product's name, the caller's address, the path, the status, the time and the sizes. A path that isn't one of the three is not shown. Never keys, query strings or message text.
