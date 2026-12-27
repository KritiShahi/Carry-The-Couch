variable "region" {
  description = "AWS region for everything"
  type        = string
  default     = "us-east-1"
}

variable "github_owner" {
  description = "Owner of the GitHub repository, exactly as GitHub writes it"
  type        = string
}

variable "github_owner_id" {
  description = "The owner's numeric GitHub id (docs/a3_part1_howto.md says how to find it)"
  type        = string
  validation {
    condition     = can(regex("^[0-9]+$", var.github_owner_id))
    error_message = "The id is a number."
  }
}

variable "github_repository" {
  description = "Name of the GitHub repository, without the owner"
  type        = string
}

variable "images_kept" {
  description = "How many versions of each image to keep. Older ones are deleted, because storage costs money"
  type        = number
  default     = 5
}
