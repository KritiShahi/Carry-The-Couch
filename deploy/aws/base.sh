#!/usr/bin/env bash
# The AWS parts that stay between sessions (deploy/aws/base).
#   deploy/aws/base.sh plan      show what would change
#   deploy/aws/base.sh apply     show it, ask, then do it
#   deploy/aws/base.sh output    show the values other steps need
# Uses the AWS profile "couch", or the one in AWS_PROFILE.
set -euo pipefail
cd "$(dirname "$0")/base"
export AWS_PROFILE=${AWS_PROFILE:-couch}

case "${1:-}" in plan|apply|output) ;; *) echo "usage: $0 plan|apply|output" >&2; exit 2 ;; esac
# `aws login` needs version 2. Another Python on the Mac may bring version 1 and come first, so look for Homebrew's too.
for dir in "" /opt/homebrew/bin: /usr/local/bin:; do
    if PATH="$dir$PATH" aws --version 2>&1 | grep -q '^aws-cli/2'; then PATH="$dir$PATH"; found_aws=1; break; fi
done
[ -n "${found_aws:-}" ] || { echo "the aws command, version 2, is not installed: brew install awscli" >&2; exit 1; }
command -v terraform >/dev/null || { echo "terraform is not installed" >&2; exit 1; }
[ -f terraform.tfvars ] || { echo "copy terraform.tfvars.example to terraform.tfvars and fill it in" >&2; exit 1; }

region=$(sed -n 's/^ *region *= *"\([^"]*\)".*/\1/p' terraform.tfvars)
region=${region:-us-east-1}
who=$(aws sts get-caller-identity --query '[Account,Arn]' --output text)
account=${who%%[[:space:]]*}
arn=${who##*[[:space:]]}
case $arn in *:root) echo "this is the root user; use a profile with its own user or role" >&2; exit 1 ;; esac
echo "AWS account $account, region $region, as $arn"

# Terraform's own record of what it made. It has to exist before Terraform can start.
state="couch-tfstate-$account"
if ! found=$(aws s3api head-bucket --bucket "$state" 2>&1); then
    case $found in *404*) ;; *) echo "cannot look at the bucket $state: $found" >&2; exit 1 ;; esac
    [ "$1" = apply ] || { echo "The state bucket $state does not exist yet; the first '$0 apply' makes it." >&2; exit 1; }
    read -r -p "Create the bucket $state for Terraform's state? Type yes: " answer
    [ "$answer" = yes ] || exit 1
    if [ "$region" = us-east-1 ]; then aws s3api create-bucket --bucket "$state" --region "$region" >/dev/null
    else aws s3api create-bucket --bucket "$state" --region "$region" \
        --create-bucket-configuration "LocationConstraint=$region" >/dev/null; fi
fi
if [ "$1" = apply ]; then      # each time, in case an earlier run stopped halfway
    aws s3api put-bucket-versioning --bucket "$state" --versioning-configuration Status=Enabled
    aws s3api put-public-access-block --bucket "$state" --public-access-block-configuration \
        BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
fi

terraform init -input=false -reconfigure -backend-config="bucket=$state" -backend-config="region=$region" >/dev/null
terraform "$1"
