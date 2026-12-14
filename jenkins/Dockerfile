
FROM docker:cli AS docker-cli

FROM jenkins/jenkins:lts-jdk21

USER root

COPY --from=docker-cli /usr/local/bin/docker /usr/local/bin/docker

COPY --from=docker-cli /usr/local/libexec/docker/cli-plugins/ /usr/local/lib/docker/cli-plugins/

RUN chmod +x /usr/local/bin/docker \
    && chmod +x /usr/local/lib/docker/cli-plugins/* \
    && usermod -aG 0 jenkins

USER jenkins