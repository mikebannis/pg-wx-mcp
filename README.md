# pg-wx-mcp

Says which coming days may be flyable at a paragliding launch, using wind from the HRRR and RRFS models. It answers over MCP for Claude and over plain HTTP for Siri. The only site so far is `lookout-golden`: Lookout Mountain in Golden, CO, judged on noon wind.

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

HRRR reaches about two days out and RRFS about three.

Past dates use Open-Meteo's archive of the same models, back to March 23, 2021 for HRRR and September 26, 2026 for RRFS. They show what the models said shortly beforehand, not what was measured. Over MCP, `get_past_days` judges a range of up to 92 days at once.

## How days are judged

Each site has its own limits. For Lookout, NE, E and SE wind is flyable, N and S is maybe, and SW, W, NW or anything over 20 mph sustained is not. The worse of the surface and 6800' winds counts. If one model rules a day out and the other doesn't, it's a maybe. Gusts are read out but not judged.

If either model has SW, W or NW wind of 20 mph or more between 7,000' and 12,000' on a listed day, the reply adds the lowest altitude where that happens, such as "but wind at 10k is west 21". It doesn't change the verdict.

"Surface" is 10 m above the model's own ground. The models smooth the hill, so for Lookout that is roughly 6000' in HRRR and 6400' in RRFS, well below launch.

## Add a site

In `forecast.py`, define a `Site` like `LOOKOUT` and add it to `SITES`. HRRR and RRFS only cover the continental US and nearby areas.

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

## Deploy

These steps run it as a systemd service behind an existing Apache site with HTTPS. The files in `deploy/` assume the user `mikebannister` and the folder `~/code/pg-wx-mcp`.

As the normal user, with [uv](https://docs.astral.sh/uv/) installed:

```sh
git clone https://github.com/mikebannis/pg-wx-mcp.git ~/code/pg-wx-mcp
cd ~/code/pg-wx-mcp
uv sync --no-dev --python 3.12
```

Start the service:

```sh
sudo cp deploy/pg-wx-mcp.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now pg-wx-mcp
curl 'http://127.0.0.1:8787/pg-wx-mcp/flyable?site=lookout-golden'
```

Connect Apache. Restart only if `configtest` says `Syntax OK`:

```sh
sudo cp deploy/apache-pg-wx-mcp.conf /etc/apache2/conf-available/pg-wx-mcp.conf
sudo a2enmod proxy proxy_http
sudo a2enconf pg-wx-mcp
sudo apache2ctl configtest
sudo systemctl restart apache2
```

To undo the Apache part, run `sudo a2disconf pg-wx-mcp` and `sudo systemctl reload apache2`.

To update later, run `git pull`, `uv sync --no-dev --python 3.12` and `sudo systemctl restart pg-wx-mcp`.
