# syntax=docker/dockerfile:1
FROM node:22-alpine AS build
ARG NPM_REGISTRY=https://registry.npmjs.org
ARG VITE_API_BASE_URL=
ARG VITE_API_KEY=
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci --registry "$NPM_REGISTRY" --no-audit --no-fund
COPY . .
RUN printf 'VITE_API_BASE_URL=%s\nVITE_API_KEY=%s\n' "$VITE_API_BASE_URL" "$VITE_API_KEY" > .env.production \
    && npm run build \
    && rm .env.production

FROM nginx:1.27-alpine
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /app/dist /usr/share/nginx/html
EXPOSE 80
