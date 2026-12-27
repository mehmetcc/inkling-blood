#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

static volatile sig_atomic_t g_inkling_http_stop = 0;

static void inkling_handle_stop_sig(int sig) {
    (void)sig;
    g_inkling_http_stop = 1;
}

static void inkling_install_signals(void) {
    g_inkling_http_stop = 0;
    signal(SIGPIPE, SIG_IGN);
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = inkling_handle_stop_sig;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0; // no SA_RESTART so poll()/accept() wake immediately on Ctrl+C / SIGTERM
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
}

int32_t inkling_http_listen(const uint8_t *host_ptr, size_t host_len, uint32_t port) {
    inkling_install_signals();

    char host[128];
    if (!host_ptr || host_len == 0) {
        strcpy(host, "127.0.0.1");
    } else {
        size_t n = host_len < sizeof(host) - 1 ? host_len : sizeof(host) - 1;
        memcpy(host, host_ptr, n);
        host[n] = '\0';
    }

    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;

    int yes = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    if (strcmp(host, "0.0.0.0") == 0 || strcmp(host, "*") == 0) {
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
    } else if (strcmp(host, "localhost") == 0) {
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    } else if (inet_pton(AF_INET, host, &addr.sin_addr) != 1) {
        close(fd);
        return -1;
    }

    if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        close(fd);
        return -1;
    }
    if (listen(fd, 16) != 0) {
        close(fd);
        return -1;
    }
    return fd;
}

// Returns:
//   >= 0 : accepted client socket fd
//   -1   : poll timed out (caller should check idle-unload timer)
//   -2   : SIGINT/SIGTERM received or fatal listen error (caller should shut down cleanly)
int32_t inkling_http_accept_poll(int32_t listen_fd, uint32_t timeout_ms) {
    if (g_inkling_http_stop) return -2;
    if (listen_fd < 0) return -2;

    struct pollfd pfd;
    pfd.fd = listen_fd;
    pfd.events = POLLIN;
    pfd.revents = 0;

    int r = poll(&pfd, 1, (int)timeout_ms);
    if (g_inkling_http_stop) return -2;
    if (r == 0) return -1;
    if (r < 0) {
        if (errno == EINTR) return g_inkling_http_stop ? -2 : -1;
        return -2;
    }
    if (!(pfd.revents & POLLIN)) {
        return (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) ? -2 : -1;
    }

    int cfd = accept(listen_fd, NULL, NULL);
    if (cfd < 0) {
        if (errno == EINTR && g_inkling_http_stop) return -2;
        return -1;
    }
    int yes = 1;
#ifdef SO_NOSIGPIPE
    setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &yes, sizeof(yes));
#endif
    setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &yes, sizeof(yes));
    struct timeval tv;
    tv.tv_sec = 30;
    tv.tv_usec = 0;
    setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    return cfd;
}

static int64_t parse_content_length_hdr(const uint8_t *buf, size_t hdr_len) {
    const char *needle = "content-length:";
    size_t nlen = 15;
    size_t i = 0;
    while (i + nlen < hdr_len) {
        // Match at start of header line (after \n)
        if (buf[i] == '\n') {
            size_t p = i + 1;
            if (p + nlen <= hdr_len) {
                int match = 1;
                for (size_t k = 0; k < nlen; k++) {
                    if (tolower((unsigned char)buf[p + k]) != needle[k]) {
                        match = 0;
                        break;
                    }
                }
                if (match) {
                    p += nlen;
                    while (p < hdr_len && (buf[p] == ' ' || buf[p] == '\t')) p++;
                    int64_t val = 0;
                    int has_digit = 0;
                    while (p < hdr_len && buf[p] >= '0' && buf[p] <= '9') {
                        val = val * 10 + (int64_t)(buf[p] - '0');
                        has_digit = 1;
                        p++;
                    }
                    return has_digit ? val : 0;
                }
            }
        }
        i++;
    }
    return 0;
}

// Reads one complete HTTP/1.1 request (headers + Content-Length body) into `out_buf`.
// Returns: 1 = complete request, 0 = EOF/socket error, -1 = request exceeds `out_cap`.
int32_t inkling_http_read_req(
    int32_t client_fd,
    uint8_t *out_buf,
    size_t out_cap,
    uint64_t *out_len_ptr,
    size_t out_len_cap
) {
    if (out_len_ptr && out_len_cap > 0) out_len_ptr[0] = 0;
    if (client_fd < 0 || !out_buf || out_cap < 16) return 0;

    size_t total = 0;
    size_t hdr_end = 0;
    size_t want_total = 0;

    while (total < out_cap) {
        ssize_t n = recv(client_fd, out_buf + total, out_cap - total, 0);
        if (n < 0) {
            if (errno == EINTR) {
                if (g_inkling_http_stop) return 0;
                continue;
            }
            return 0;
        }
        if (n == 0) {
            break;
        }
        total += (size_t)n;

        if (hdr_end == 0 && total >= 4) {
            for (size_t i = 0; i + 3 < total; i++) {
                if (out_buf[i] == '\r' && out_buf[i + 1] == '\n' &&
                    out_buf[i + 2] == '\r' && out_buf[i + 3] == '\n') {
                    hdr_end = i + 4;
                    int64_t cl = parse_content_length_hdr(out_buf, hdr_end);
                    if (cl < 0) cl = 0;
                    if (hdr_end + (size_t)cl > out_cap) {
                        return -1;
                    }
                    want_total = hdr_end + (size_t)cl;
                    break;
                }
            }
        }
        if (hdr_end > 0 && total >= want_total) {
            if (out_len_ptr && out_len_cap > 0) out_len_ptr[0] = (uint64_t)want_total;
            return 1;
        }
    }
    if (hdr_end == 0 && total >= out_cap) return -1;
    return 0;
}

int32_t inkling_http_write_all(int32_t client_fd, const uint8_t *data, size_t len) {
    if (client_fd < 0) return 0;
    size_t off = 0;
    while (off < len) {
        ssize_t n = send(client_fd, data + off, len - off, 0);
        if (n < 0) {
            if (errno == EINTR) {
                if (g_inkling_http_stop) return 0;
                continue;
            }
            return 0;
        }
        if (n == 0) return 0;
        off += (size_t)n;
    }
    return 1;
}

void inkling_http_close(int32_t fd) {
    if (fd >= 0) close(fd);
}
