# syntax=docker/dockerfile:1
# The frontend image: the Vite build served by nginx as a normal user (101), on port 8080. Build from this folder: docker build -t couch-frontend .
FROM node:24-slim AS build
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci
COPY . .
RUN npm test && npm run build

FROM nginxinc/nginx-unprivileged:1.29-alpine
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /app/dist /usr/share/nginx/html
EXPOSE 8080
