# Free private deployment on Oracle Cloud

This path runs the existing Docker Compose stack on one OCI Always Free Ampere VM. It keeps the trained model, knowledge data, pgvector, Ollama, and app state on the VM. Caddy supplies HTTPS and a single-user password gate. The web bundle does not contain the backend API key.

OCI currently lists up to 2 OCPUs and 12 GB RAM for Always Free Ampere A1 compute. Availability depends on region capacity; account verification may be required. Use only resources marked **Always Free** in the OCI console. See [OCI Always Free resources](https://docs.oracle.com/en-us/iaas/Content/FreeTier/freetier_topic-Always_Free_Resources.htm).

## 1. Create the free VM

In OCI, create an Ubuntu 24.04 ARM64 VM with the Always Free Ampere A1 shape, 2 OCPUs, and 12 GB RAM. Reserve a public IP. In the network security list, allow TCP 22 only from your IP and TCP 80/443 from the internet. Do not open 8000, 8080, 5432, 9090, or 5000.

Point a hostname you control at the VM public IP. A free dynamic DNS hostname such as DuckDNS works for a demo. Caddy obtains and renews TLS certificates for a valid public hostname.

## 2. Package the local model and knowledge data

From the repository root on the computer that has the trained model and processed data:

```powershell
python scripts/package_deployment_assets.py
scp .deploy-assets/resolveai-assets.tar.gz ubuntu@YOUR_VM_IP:~/resolveai-assets.tar.gz
```

The archive contains only the classifier files, evaluation baseline, and Bitext knowledge CSV. It is written under `.deploy-assets/`, which Git ignores. Do not commit the archive.

## 3. Prepare the VM

SSH into the VM, install Docker Engine and the Compose plugin using Docker's official Ubuntu instructions, then clone the repository and extract the uploaded assets:

```bash
git clone https://github.com/RajuKumar077/resolve-ai.git
cd resolve-ai
tar -xzf ~/resolveai-assets.tar.gz -C .
cp .env.example .env
chmod 600 .env
```

Edit `.env` on the VM. Set strong random values for `POSTGRES_PASSWORD`, `GRAFANA_ADMIN_PASSWORD`, `RESOLVEAI_API_KEYS`, and `RESOLVEAI_ACCESS_PASSWORD`. Set `RESOLVEAI_DOMAIN` to the hostname pointed at this VM. Never put these values in Git or send them in chat.

The OCI Compose override sets the LLM to the local `ollama` service, selects pgvector, sets the deployed origin, and leaves the frontend API key empty. Caddy requires the browser login and injects `RESOLVEAI_API_KEYS` server-side when it forwards API requests.

## 4. Start and seed the stack

```bash
docker compose -f docker-compose.yml -f deploy/oci/docker-compose.yml --profile public up -d --build
docker compose -f docker-compose.yml -f deploy/oci/docker-compose.yml exec ollama ollama pull llama3.2:3b
docker compose -f docker-compose.yml -f deploy/oci/docker-compose.yml exec api python -m app.rag.index_knowledge
```

Open `https://YOUR_HOSTNAME`. Sign in with the `RESOLVEAI_ACCESS_USER` and `RESOLVEAI_ACCESS_PASSWORD` values. Check `docker compose ... ps`, then verify `/health`, an intent prediction, and a cited `/assist` reply. The first API start downloads `all-mpnet-base-v2`; first startup and Ollama generation can be slow on a small CPU VM.

## Notes

- The VM and its named volumes must stay within OCI Always Free allowances. Keep backups of Postgres data; a free VM is not a managed production service.
- The basic-auth gate is for a private, single-user demo. It does not provide individual accounts, team roles, or audit identity.
- If the VM is stopped, the app is offline. OCI may have no free A1 capacity in the selected region.
- The local model and CSV are transferred over SSH and remain outside Git.
