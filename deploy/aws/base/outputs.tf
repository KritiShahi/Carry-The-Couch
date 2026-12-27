output "replay_store" {
  description = "SIM_REPLAY_STORE on AWS"
  value       = "s3://${aws_s3_bucket.data.id}/replays"
}

output "github_variables" {
  description = "Set these in GitHub: Settings > Secrets and variables > Actions > Variables"
  value = {
    AWS_REGION   = var.region
    AWS_ROLE_ARN = aws_iam_role.github.arn
  }
}
