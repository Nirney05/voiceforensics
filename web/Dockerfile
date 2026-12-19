FROM node:22-alpine AS build
WORKDIR /web
COPY . .
ARG VF_API_BASE=http://api:8000
ENV VF_API_BASE=$VF_API_BASE NEXT_TELEMETRY_DISABLED=1
RUN --mount=type=secret,id=build_ca,required=false \
    if [ -s /run/secrets/build_ca ]; then export NODE_EXTRA_CA_CERTS=/run/secrets/build_ca; fi; \
    npm ci --cache /tmp/vf-npm --no-audit --no-fund && npm run build \
    && rm -rf node_modules /tmp/vf-npm

FROM node:22-alpine
WORKDIR /web
ENV NODE_ENV=production NEXT_TELEMETRY_DISABLED=1 HOSTNAME=0.0.0.0
COPY --from=build /web/.next/standalone ./
COPY --from=build /web/.next/static ./.next/static
COPY --from=build /web/public ./public
USER node
EXPOSE 3000
CMD ["node", "server.js"]
