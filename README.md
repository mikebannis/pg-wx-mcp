# pg-wx-mcp

Says which coming days may be flyable at a paragliding launch, using wind from the HRRR and RRFS models. It answers over MCP for Claude and over plain HTTP for Siri. It covers the 19 Colorado sites that [RMHPA](https://www.rmhpa.org/flying-sites) has pages for and doesn't mark closed, each judged on every hour from sunrise to sunset. `list_sites` gives their keys and limits, and `find_sites_nearby` finds the ones within a distance of a place, with a brief outlook for each. `get_day_timeline` goes hour by hour from sunrise to sunset and says when each model has a site turning on and off.

Data comes from [Open-Meteo](https://open-meteo.com/), whose free tier is for non-commercial use.

These are the models' free-air winds. The models smooth out the hill, so they won't show thermals or upslope flow on launch. "Flyable" here means only that the wind forecast fits the site's limits, not that it's safe to fly.

## Run it

```sh
uv sync
uv run python app.py
curl 'http://localhost:8787/pg-wx-mcp/flyable?site=lookout-golden'
```

`/pg-wx-mcp/flyable` takes:

- `site` (required): the site's key.
- `date`: `yesterday`, `today`, `tomorrow` or `YYYY-MM-DD`, to detail one day instead of listing the flyable ones.
- `format=json`: full detail, including exact degrees, winds aloft and model run times.

HRRR reaches about two days out and RRFS about three. When a model stops partway through a day, the reply says when it ends, and later hours are judged on the other model alone.

Forecasts are saved for 30 minutes and shared by everyone. If Open-Meteo is down, the last copy is used for up to 3 hours, and the reply starts by saying how old it is. JSON and MCP replies also have `freshness`, which says when each model's run started and when a newer one is expected. HRRR runs every hour, but only every sixth run reaches past 18 hours, so tomorrow's numbers are often from an older run than today's.

Weather data by [Open-Meteo.com](https://open-meteo.com/), used under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Its free service is for non-commercial use.

Past dates use Open-Meteo's archive of the same models, back to March 23, 2021 for HRRR and September 26, 2026 for RRFS. They show what the models said shortly beforehand, not what was measured. Over MCP, `get_past_days` judges a range of up to 92 days at once. The archive can be slow and refuses simultaneous requests, so the app sends one at a time and pauses for a minute after a timeout or refusal.

Over MCP, the server also sends assistants guidance on which tool to use and how to treat the results. It is `INSTRUCTIONS` in `app.py`.

## How days are judged

Every whole hour from sunrise to sunset is judged, leaving out today's past ones. They are grouped into morning (before 11 AM), midday, and a last period: afternoon from 2 PM when the sun sets before 6 PM, or evening from 4 PM when it sets later. Each period takes its best hour's verdict and says if only part of it is usable, and the day takes its best period's. A typical answer is "flyable in the morning and west in the afternoon". It doesn't judge how risky or abrupt a change of wind is. Winds aloft and reasons describe one of the day's best hours, the nearest to when the site is usually flown (`hour` in `list_sites`).

Each site has its own limits, taken from its page on [rmhpa.org](https://www.rmhpa.org/flying-sites) using the paraglider speeds. Each launch at a site has its own wind directions, and a day is as good as its best launch. At Lookout, for example, 50 degrees is flyable from North launch but only a maybe from South. Anything over the site's sustained limit, 15 mph at Lookout, rules out every launch. The worse of the surface and launch-altitude winds counts. A launch the club reserves for pilots very experienced there is never better than a maybe. The reply names the launches when only some of them suit the day. If one model rules a day out and the other doesn't, it's a maybe. Gusts are read out but not judged. The club gives no wind directions for Copper or Aspen, so wind that matches the way a launch faces there is only a maybe.

Strong wind aloft adds a warning with the lowest altitude where it happens in any of the day's best hours. For the Front Range sites that means SW, W or NW wind of 20 mph or more up to 14,000', and for the mountain and western sites, wind from any direction up to 18,000'. Villa Grove warns from 15 mph. It sounds like "but wind at 10k is west 21". It doesn't change the verdict.

The JSON and MCP replies give `reasons` for every day that isn't flyable, such as "HRRR surface wind is 24 mph, over the 15 mph limit". A wind from the wrong direction gets only that reason, such as "HRRR surface wind is strong west (270 degrees), the wrong direction", because no speed would make it work. The `list_sites` tool returns each site's limits.

"Surface" is 10 m above the model's own ground. The models smooth the hill, so for Lookout that is roughly 6000' in HRRR and 6400' in RRFS, well below launch.

## Add a site

In `forecast.py`, define a `Site` like `LOOKOUT` and add it to `SITES`. Give it one `Launch` for each place to take off from. Directions are ranges in degrees, clockwise, so `Arc(338, 22)` crosses north. HRRR and RRFS only cover the continental US and nearby areas.

Run the tests with `uv run pytest`.

## Connect Claude Code

With the server running:

```sh
claude mcp add --transport http pg-wx http://localhost:8787/pg-wx-mcp/mcp
```

Claude on the web and on phones connects from Anthropic's servers, so it needs a public HTTPS address and can't reach a laptop directly.

## Connect Siri

In the Shortcuts app, create a shortcut named "Launch wind" with two actions:

1. **Get Contents of URL**, set to the `/pg-wx-mcp/flyable?site=lookout-golden` address.
2. **Speak Text**, set to the contents of the URL.

Then say "Hey Siri, launch wind".

- On the Mac running the server, use `http://localhost:8787/pg-wx-mcp/flyable?site=lookout-golden`.
- On an iPhone on the same Wi-Fi, start the server with `PG_WX_HOST=0.0.0.0 uv run python app.py` and use `http://<mac-name>.local:8787/pg-wx-mcp/flyable?site=lookout-golden`. `scutil --get LocalHostName` prints the Mac's name. This lets anything on that network reach the server, so use it only on networks you trust.

## Settings

- `PG_WX_HOST`: listening address, default `127.0.0.1`.
- `PG_WX_PORT`: listening port, default `8787`.
- `PG_WX_ALLOWED_HOSTS`: comma-separated public hostnames allowed to reach the MCP endpoint, needed once it runs behind a real domain.

## Versions

Every pull request has to raise the version, and the tests fail if it doesn't:

```sh
uv version --bump minor
```

Use `patch` for a fix, `minor` for a new feature, and `major` for a change that breaks existing shortcuts or tool calls. This updates `pyproject.toml` and `uv.lock`, so commit both. MCP clients see the version in the server info.

## Deploy

Every pull request and every push to `main` runs the tests. When they pass on `main`, GitHub Actions deploys to the server. The workflow is `.github/workflows/ci.yml`.

The deploy key can only run `/usr/local/sbin/deploy-pg-wx-mcp`. That script updates to the latest `main`, syncs packages, restarts the service and checks that it answers. If a step fails, it goes back to the previous commit and the job fails. It keeps going if the connection drops, and it leaves a log in `/var/log/pg-wx-deploy`.

To undo a change, revert it on GitHub and merge the revert. Don't force-push `main`, because the script only fast-forwards.

### What runs where

- `pg-wx-deploy` owns the app in `/srv/pg-wx-mcp` and its Python in `/opt/pg-wx-mcp/python`. Its only `sudo` right is restarting the service.
- `pg-wx` runs the service. It can read the app but not change it.
- `/usr/local/bin/uv` should be the same version as in the workflow. Update both together.
- The GitHub environment `production` holds `DEPLOY_HOST`, `DEPLOY_USER`, `DEPLOY_SSH_KEY` and `DEPLOY_KNOWN_HOSTS`, and only accepts the `main` branch.

Merging does not update the installed copies of the files in `deploy/`. After changing one, install it by hand with the matching command below.

### Set up a server

This assumes an existing Apache site with HTTPS, and [uv](https://docs.astral.sh/uv/) already downloaded to `~/.local/bin`. Run it from a folder holding the files in `deploy/`.

Create the users and folders. Root owns the deploy user's home folder, so a deploy can't change what its own key is allowed to do.

```sh
sudo adduser --system --group --no-create-home --home /nonexistent pg-wx
sudo adduser --disabled-password --gecos "" --no-create-home --home /home/pg-wx-deploy --shell /bin/sh pg-wx-deploy
sudo install -d -o root -g root -m 755 /home/pg-wx-deploy /home/pg-wx-deploy/.ssh
sudo install -d -o pg-wx-deploy -g pg-wx-deploy -m 755 /srv/pg-wx-mcp /opt/pg-wx-mcp /var/cache/pg-wx-deploy
sudo install -d -o pg-wx-deploy -g pg-wx-deploy -m 750 /var/log/pg-wx-deploy
```

Install the app:

```sh
sudo install -o root -g root -m 755 ~/.local/bin/uv /usr/local/bin/uv
sudo -u pg-wx-deploy -H git clone https://github.com/mikebannis/pg-wx-mcp.git /srv/pg-wx-mcp
sudo -u pg-wx-deploy -H env UV_PYTHON_INSTALL_DIR=/opt/pg-wx-mcp/python UV_PYTHON_PREFERENCE=only-managed UV_CACHE_DIR=/var/cache/pg-wx-deploy sh -c 'cd /srv/pg-wx-mcp && /usr/local/bin/uv sync --locked --no-dev --python 3.12'
```

Install the deploy script, its `sudo` rule and the public half of the deploy key:

```sh
sudo install -o root -g root -m 755 deploy-pg-wx-mcp /usr/local/sbin/deploy-pg-wx-mcp
sudo visudo -cf sudoers-pg-wx-deploy && sudo install -o root -g root -m 440 sudoers-pg-wx-deploy /etc/sudoers.d/pg-wx-deploy
echo 'restrict,command="/usr/local/sbin/deploy-pg-wx-mcp" ssh-ed25519 PUBLIC_KEY pg-wx-mcp-github-actions' | sudo tee /home/pg-wx-deploy/.ssh/authorized_keys
```

Start the service:

```sh
sudo install -o root -g root -m 644 pg-wx-mcp.service /etc/systemd/system/pg-wx-mcp.service
sudo systemctl daemon-reload
sudo systemctl enable pg-wx-mcp
sudo systemctl restart pg-wx-mcp
curl 'http://127.0.0.1:8787/pg-wx-mcp/flyable?site=lookout-golden'
```

Connect Apache. Restart only if `configtest` says `Syntax OK`:

```sh
sudo cp apache-pg-wx-mcp.conf /etc/apache2/conf-available/pg-wx-mcp.conf
sudo a2enmod proxy proxy_http
sudo a2enconf pg-wx-mcp
sudo apache2ctl configtest
sudo systemctl restart apache2
```

To undo the Apache part, run `sudo a2disconf pg-wx-mcp` and `sudo systemctl reload apache2`.
