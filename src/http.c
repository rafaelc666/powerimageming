#define _GNU_SOURCE
#include "motor.h"

#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <unistd.h>

#define MAX_HEADER 16384
#define MAX_BODY   (2 * 1024 * 1024)

static const char *status_text(int code)
{
    switch (code) {
    case 200: return "OK";
    case 202: return "Accepted";
    case 400: return "Bad Request";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 409: return "Conflict";
    case 429: return "Too Many Requests";
    case 500: return "Internal Server Error";
    case 503: return "Service Unavailable";
    default:  return "OK";
    }
}

static int send_all(int fd, const char *p, size_t n)
{
    while (n) {
        ssize_t w = send(fd, p, n, MSG_NOSIGNAL);
        if (w <= 0)
            return -1;
        p += w;
        n -= (size_t)w;
    }
    return 0;
}

/*
 * Lê a requisição inteira: cabeçalho até CRLFCRLF e o corpo conforme
 * Content-Length. Retorna 0 em sucesso.
 */
static int read_request(int fd, char *buf, size_t cap, size_t *hlen, size_t *total)
{
    size_t used = 0;
    *hlen = 0;
    *total = 0;

    while (used < cap - 1) {
        ssize_t r = recv(fd, buf + used, cap - 1 - used, 0);
        if (r <= 0)
            return -1;
        used += (size_t)r;
        buf[used] = '\0';

        char *end = strstr(buf, "\r\n\r\n");
        if (!end)
            continue;

        *hlen = (size_t)(end - buf) + 4;
        long clen = 0;
        for (char *line = buf; line < end; line = strstr(line, "\r\n")) {
            line += 2;
            if (strncasecmp(line, "Content-Length:", 15) == 0)
                clen = strtol(line + 15, NULL, 10);
        }
        if (clen < 0 || clen > MAX_BODY)
            return -1;

        while (used < *hlen + (size_t)clen) {
            ssize_t r2 = recv(fd, buf + used, cap - 1 - used, 0);
            if (r2 <= 0)
                return -1;
            used += (size_t)r2;
            buf[used] = '\0';
        }
        buf[*hlen + (size_t)clen] = '\0';
        *total = *hlen + (size_t)clen;
        return 0;
    }
    return -1;
}

static void handle_client(int fd, HttpHandler handler, void *ud)
{
    char *buf = malloc(MAX_HEADER + MAX_BODY + 1);
    if (!buf)
        return;

    size_t hlen = 0, total = 0;
    if (read_request(fd, buf, MAX_HEADER + MAX_BODY + 1, &hlen, &total) != 0) {
        const char *bad = "HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\n"
                          "Connection: close\r\n\r\n";
        send_all(fd, bad, strlen(bad));
        free(buf);
        return;
    }

    HttpReq req = {0};
    char *line_end = strstr(buf, "\r\n");
    if (line_end)
        *line_end = '\0';
    char *sp1 = strchr(buf, ' ');
    if (!sp1) {
        free(buf);
        return;
    }
    *sp1 = '\0';
    req.method = buf;
    req.path = sp1 + 1;
    char *sp2 = strchr(req.path, ' ');
    if (sp2)
        *sp2 = '\0';

    char *body = buf + hlen;
    req.body = body;
    req.body_len = (int)(total - hlen);

    HttpResp resp = { .status = 200, .body = NULL, .body_len = 0,
                      .ctype = "application/json" };
    handler(&req, &resp, ud);

    const char *ctype = resp.ctype ? resp.ctype : "application/json";
    size_t blen = resp.body_len ? resp.body_len
                                : (resp.body ? strlen(resp.body) : 0);

    char head[512];
    int hn = snprintf(head, sizeof head,
                      "HTTP/1.1 %d %s\r\nContent-Type: %s\r\n"
                      "Content-Length: %zu\r\nConnection: close\r\n\r\n",
                      resp.status, status_text(resp.status), ctype, blen);
    if (hn > 0)
        send_all(fd, head, (size_t)hn);
    if (blen)
        send_all(fd, resp.body, blen);

    free(resp.body);
    free(buf);
}

int http_serve(int port, HttpHandler handler, void *ud, char *err, size_t errlen)
{
    signal(SIGPIPE, SIG_IGN);

    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        snprintf(err, errlen, "socket: %s", strerror(errno));
        return -1;
    }
    int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof addr);
    addr.sin_family = AF_INET;
    addr.sin_port = htons((unsigned short)port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK); /* só 127.0.0.1 */

    if (bind(fd, (struct sockaddr *)&addr, sizeof addr) != 0) {
        snprintf(err, errlen, "bind 127.0.0.1:%d: %s", port, strerror(errno));
        close(fd);
        return -1;
    }
    if (listen(fd, 32) != 0) {
        snprintf(err, errlen, "listen: %s", strerror(errno));
        close(fd);
        return -1;
    }

    for (;;) {
        int c = accept(fd, NULL, NULL);
        if (c < 0) {
            if (errno == EINTR)
                continue;
            break;
        }
        handle_client(c, handler, ud);
        close(c);
    }
    close(fd);
    return 0;
}
