# Uploading this project to GitHub

1. Create an empty GitHub repository named `caffeine-pk-modeling-synthetic` (do not initialize it with a README, licence, or `.gitignore`, because these are already included here).
2. From a terminal, change directory to the extracted project folder.
3. Run:

```bash
git init
git add .
git commit -m "Add reproducible synthetic caffeine PK modeling project"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/caffeine-pk-modeling-synthetic.git
git push -u origin main
```

Replace `YOUR-USERNAME` with your GitHub username. Also replace the placeholder repository URL in `CITATION.cff` before publishing.

Do not add API keys, passwords, or other credentials to this repository.
