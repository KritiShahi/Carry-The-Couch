terraform {
  required_version = ">= 1.11"          # locking the state in S3 itself, without DynamoDB
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.75"
    }
  }
  # The bucket and region are given by deploy/aws/base.sh, because the bucket name contains the account number.
  backend "s3" {
    key          = "base.tfstate"
    use_lockfile = true
    encrypt      = true
  }
}

provider "aws" {
  region = var.region
  default_tags {
    tags = { Project = "carry-the-couch", Part = "base" }
  }
}
