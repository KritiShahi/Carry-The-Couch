# A3 part 1: images, replay storage and the AWS base

What changed:

| Part | Before | Now |
|---|---|---|
| Model | Mounted from `models/` | Inside the Ray image. The build makes it from the v16 checkpoint and fails if the fingerprint is not the expected one |
| Replays | Always `data/replays/` | The same on the Mac. With `SIM_REPLAY_STORE=s3://bucket/folder` they go to S3 |
| API metrics | `/api/metrics`, open to every visitor | Port 9102, which nothing publishes. Prometheus reads it inside the cluster |
| API and page images | The page ran as root on port 80 | Both run as a normal user and can't change their own files. The page listens on 8080 |
| Images on GitHub | Built after a merge | Built, scanned with Trivy, and pushed to AWS once AWS is set up |

## 1. Try it with Docker Compose

Needs Docker running and about 5 GB of free disk. The jobs in the database and `data/replays/` stay.

```bash
make ci
```

```bash
docker compose up --build -d
```

Open http://localhost:8080, run a small job and watch it to the end. Then check three things:

```bash
curl -s -o /dev/null -w '%{http_code}\n' http://localhost:8080/api/metrics
```

`404`: the metrics are private.

```bash
docker compose exec api python -c "import urllib.request as u; print(u.urlopen('http://localhost:9102/metrics').read().decode()[:300])"
```

Some lines of metrics: they still work inside.

```bash
docker compose exec dispatcher ls -l /app/models
```

`v16_s0_serving.pt`, which now comes from the image.

```bash
docker compose down
```

Leave out `-v`: it would delete the job database.

**The kind cluster** keeps running its old images. Leave it until part 2, which recreates it.

## 2. Create the AWS base

You need the AWS command line (version 2.32 or newer) and Terraform (1.15 or newer):

```bash
brew install awscli hashicorp/tap/terraform
```

Sign in with your own IAM user, not root. No key is stored; the sign-in lasts up to 12 hours, then run this again.

```bash
/opt/homebrew/bin/aws login --profile couch
```

```bash
/opt/homebrew/bin/aws sts get-caller-identity --profile couch
```

The `Arn` should end in `user/` and your user's name.

It creates a private bucket for replays and backups, three image repositories, a role that lets GitHub push images
from `main`, and a small bucket for Terraform's own record. None of it is charged by the hour. You pay for what is
stored, mostly images: about $0.10 per GB a month, and only the newest 5 versions are kept.

**Fill in your values.** Copy the example, then edit the copy. It stays out of git.

```bash
cp deploy/aws/base/terraform.tfvars.example deploy/aws/base/terraform.tfvars
```

Your GitHub id is the number after `"id":` on `https://api.github.com/users/YOUR-GITHUB-NAME`.

**Create it.** Read the list before typing `yes`: the first time, everything is "to add" and nothing "to destroy".

```bash
make aws-base
```

At the end it prints `replay_store` and `github_variables`. Commit the new file `deploy/aws/base/.terraform.lock.hcl`.

**Test the bucket** with the `replay_store` value. Python needs one more package to use the sign-in:

```bash
.venv/bin/pip install "botocore[crt]"
```

```bash
AWS_PROFILE=couch AWS_REGION=us-east-1 .venv/bin/python -m service.replay_store s3://couch-data-ACCOUNT/replays
```

`OK: wrote, read and removed a test file`.

## 3. Let GitHub publish the images

On GitHub, open Settings > Secrets and variables > Actions > **Variables**, and add `AWS_REGION` and `AWS_ROLE_ARN`
with the values printed above. They are not secret, and no key is stored.

After the next merge to `main`, the images job pushes the three images, tagged with the commit. Without the two
variables it only builds and scans.

## If something goes wrong

| What you see | Reason |
|---|---|
| `wrong policy: expected fingerprint` in the build | `checkpoints/mappo_mix_v16_s0/latest.pt` is not the v16 policy. If you changed the policy on purpose, change `POLICY_FINGERPRINT` in `service/dispatcher/Dockerfile` |
| The scan step fails on GitHub | It names the image. Its list shows the package and the version that fixes it. Usually a newer base image is enough |
| `Not authorized to perform sts:AssumeRoleWithWebIdentity` on GitHub | The names or the id in `terraform.tfvars` don't match GitHub's. Compare them with Settings > Actions > General > OIDC |
| `this is the root user` | The browser was signed in as root during `aws login`. Sign out there, sign in as your IAM user, and run `aws login` again |
| A job succeeds but its `replay_path` is empty | The replay couldn't be stored. The Ray worker's log says why |
