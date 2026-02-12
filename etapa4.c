/* File: atv4.c
 * Etapa 4 – Snapshot de Chandy-Lamport com Relógios Vetoriais
 *
 * Compilação: mpicc -pthread -o atv4 atv4.c
 * Execução:   mpiexec -n 3 ./atv4
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <mpi.h>
#include <unistd.h>
#include <stdbool.h>

#define BUFFER_SIZE 10
#define NUM_PROCESSES 3
#define SNAPSHOT_TAG 99

/* ==================== ESTRUTURAS ==================== */

typedef struct {
    int p[NUM_PROCESSES];
} Clock;

typedef struct {
    Clock clock;
    int src;
    int dest;
    int is_snapshot;
} Message;

typedef struct {
    Message buffer[BUFFER_SIZE];
    int front, rear, count;
    pthread_mutex_t mutex;
    pthread_cond_t condFull;
    pthread_cond_t condEmpty;
} Queue;

typedef struct {
    Message *messages;
    int message_count;
    int capacity;
} ChannelState;

typedef struct {
    bool active;
    bool recorded;
    bool markers_received[NUM_PROCESSES];
    Clock local_state;
    ChannelState incoming[NUM_PROCESSES];
} Snapshot;

/* ==================== GLOBAIS ==================== */

Queue receptionQueue;
Queue sendQueue;

Snapshot snapshot;

pthread_mutex_t snapshot_mutex;

int my_rank;
int running = 1;

/* ==================== FILA ==================== */

void initQueue(Queue *q) {
    q->front = q->rear = q->count = 0;
    pthread_mutex_init(&q->mutex, NULL);
    pthread_cond_init(&q->condFull, NULL);
    pthread_cond_init(&q->condEmpty, NULL);
}

int isQueueFull(Queue *q) { return q->count == BUFFER_SIZE; }
int isQueueEmpty(Queue *q) { return q->count == 0; }

void enqueue(Queue *q, Message msg) {
    q->buffer[q->rear] = msg;
    q->rear = (q->rear + 1) % BUFFER_SIZE;
    q->count++;
}

Message dequeue(Queue *q) {
    Message msg = q->buffer[q->front];
    q->front = (q->front + 1) % BUFFER_SIZE;
    q->count--;
    return msg;
}

/* ==================== SNAPSHOT INIT ==================== */

void init_snapshot() {
    snapshot.active = false;
    snapshot.recorded = false;

    for (int i = 0; i < NUM_PROCESSES; i++) {
        snapshot.markers_received[i] = false;
        snapshot.incoming[i].message_count = 0;
        snapshot.incoming[i].capacity = 0;
        snapshot.incoming[i].messages = NULL;
    }
}

/* ==================== RECEIVER ==================== */

void* receiver_thread(void* arg) {
    MPI_Status status;

    while (running) {

        int flag = 0;
        MPI_Iprobe(MPI_ANY_SOURCE, MPI_ANY_TAG,
                   MPI_COMM_WORLD, &flag, &status);

        if (!flag) {
            usleep(1000);
            continue;
        }

        Message msg;
        MPI_Recv(msg.clock.p, NUM_PROCESSES, MPI_INT,
                 status.MPI_SOURCE,
                 status.MPI_TAG,
                 MPI_COMM_WORLD, &status);

        msg.src = status.MPI_SOURCE;
        msg.dest = my_rank;
        msg.is_snapshot = (status.MPI_TAG == SNAPSHOT_TAG);

        pthread_mutex_lock(&receptionQueue.mutex);

        while (isQueueFull(&receptionQueue))
            pthread_cond_wait(&receptionQueue.condFull,
                              &receptionQueue.mutex);

        enqueue(&receptionQueue, msg);

        pthread_mutex_unlock(&receptionQueue.mutex);
        pthread_cond_signal(&receptionQueue.condEmpty);
    }

    return NULL;
}

/* ==================== SENDER ==================== */

void* sender_thread(void* arg) {

    while (running) {

        pthread_mutex_lock(&sendQueue.mutex);

        while (isQueueEmpty(&sendQueue))
            pthread_cond_wait(&sendQueue.condEmpty,
                              &sendQueue.mutex);

        Message msg = dequeue(&sendQueue);

        pthread_mutex_unlock(&sendQueue.mutex);
        pthread_cond_signal(&sendQueue.condFull);

        MPI_Send(msg.clock.p, NUM_PROCESSES, MPI_INT,
                 msg.dest,
                 msg.is_snapshot ? SNAPSHOT_TAG : 0,
                 MPI_COMM_WORLD);
    }

    return NULL;
}

/* ==================== RELÓGIO ==================== */

void Event(int pid, Clock *clock, const char* label) {
    clock->p[pid]++;
    printf("Evento '%s' P%d: (%d,%d,%d)\n",
           label, pid,
           clock->p[0], clock->p[1], clock->p[2]);
}

void Send(int pid, Clock *clock, int dest, const char* label) {

    clock->p[pid]++;

    Message msg;
    msg.clock = *clock;
    msg.src = pid;
    msg.dest = dest;
    msg.is_snapshot = 0;

    pthread_mutex_lock(&sendQueue.mutex);

    while (isQueueFull(&sendQueue))
        pthread_cond_wait(&sendQueue.condFull,
                          &sendQueue.mutex);

    enqueue(&sendQueue, msg);

    pthread_mutex_unlock(&sendQueue.mutex);
    pthread_cond_signal(&sendQueue.condEmpty);

    printf("Send '%s' P%d->P%d: (%d,%d,%d)\n",
           label, pid, dest,
           clock->p[0], clock->p[1], clock->p[2]);
}

/* ==================== SNAPSHOT ==================== */

void wait_until_reception_empty() {
    while (1) {
        pthread_mutex_lock(&receptionQueue.mutex);
        int empty = isQueueEmpty(&receptionQueue);
        pthread_mutex_unlock(&receptionQueue.mutex);

        if (empty) break;
        usleep(1000);
    }
}

void record_local_state(Clock *clock) {
    snapshot.local_state = *clock;
    printf("\n>>> P%d GRAVOU ESTADO LOCAL: (%d,%d,%d)\n",
           my_rank,
           clock->p[0], clock->p[1], clock->p[2]);
}

void send_marker(int dest) {

    Message marker;

    for (int i = 0; i < NUM_PROCESSES; i++)
        marker.clock.p[i] = -1;

    marker.src = my_rank;
    marker.dest = dest;
    marker.is_snapshot = 1;

    pthread_mutex_lock(&sendQueue.mutex);

    while (isQueueFull(&sendQueue))
        pthread_cond_wait(&sendQueue.condFull,
                          &sendQueue.mutex);

    enqueue(&sendQueue, marker);

    pthread_mutex_unlock(&sendQueue.mutex);
    pthread_cond_signal(&sendQueue.condEmpty);
}

void check_snapshot_complete() {

    for (int i = 0; i < NUM_PROCESSES; i++)
        if (i != my_rank && !snapshot.markers_received[i])
            return;

    printf("\n===== SNAPSHOT COMPLETO P%d =====\n", my_rank);

    printf("Estado local: (%d,%d,%d)\n",
           snapshot.local_state.p[0],
           snapshot.local_state.p[1],
           snapshot.local_state.p[2]);

    for (int i = 0; i < NUM_PROCESSES; i++) {
        if (i != my_rank) {
            printf("Canal %d->%d: %d mensagens\n",
                   i, my_rank,
                   snapshot.incoming[i].message_count);
        }
    }

    snapshot.active = false;
}

/* ==================== RECEIVE ==================== */

void Receive(int pid, Clock *clock) {

    pthread_mutex_lock(&receptionQueue.mutex);

    while (isQueueEmpty(&receptionQueue))
        pthread_cond_wait(&receptionQueue.condEmpty,
                          &receptionQueue.mutex);

    Message msg = dequeue(&receptionQueue);

    pthread_mutex_unlock(&receptionQueue.mutex);
    pthread_cond_signal(&receptionQueue.condFull);

    if (msg.is_snapshot) {

        pthread_mutex_lock(&snapshot_mutex);

        if (!snapshot.recorded) {

            snapshot.active = true;

            if (pid != 0)
                wait_until_reception_empty();

            record_local_state(clock);
            snapshot.recorded = true;

            for (int i = 0; i < NUM_PROCESSES; i++)
                if (i != pid)
                    send_marker(i);
        }

        snapshot.markers_received[msg.src] = true;

        check_snapshot_complete();

        pthread_mutex_unlock(&snapshot_mutex);
        return;
    }

    /* Mensagem normal */

    clock->p[pid]++;
    for (int i = 0; i < NUM_PROCESSES; i++)
        if (msg.clock.p[i] > clock->p[i])
            clock->p[i] = msg.clock.p[i];

    pthread_mutex_lock(&snapshot_mutex);

    if (snapshot.active &&
        !snapshot.markers_received[msg.src]) {

        ChannelState *ch = &snapshot.incoming[msg.src];

        if (ch->message_count >= ch->capacity) {
            ch->capacity = ch->capacity == 0 ? 4 : ch->capacity * 2;
            ch->messages = realloc(ch->messages,
                                   ch->capacity * sizeof(Message));
        }

        ch->messages[ch->message_count++] = msg;
    }

    pthread_mutex_unlock(&snapshot_mutex);
}

/* ==================== CENTRAL ==================== */

void* central_thread(void* arg) {

    Clock clock = {{0,0,0}};

    usleep(100000 * (my_rank + 1));

    if (my_rank == 0) {

        Event(0,&clock,"a");
        Send(0,&clock,1,"b");

        pthread_mutex_lock(&snapshot_mutex);

        snapshot.active = true;
        snapshot.recorded = true;

        record_local_state(&clock);

        for (int i = 0; i < NUM_PROCESSES; i++)
            if (i != 0)
                send_marker(i);

        pthread_mutex_unlock(&snapshot_mutex);

        Receive(0,&clock);
        Send(0,&clock,2,"d");
        Receive(0,&clock);

    } else if (my_rank == 1) {

        Send(1,&clock,0,"h");
        Receive(1,&clock);
        Receive(1,&clock);

    } else {

        Event(2,&clock,"k");
        Send(2,&clock,0,"l");
        Receive(2,&clock);
    }

    while (1) {
        pthread_mutex_lock(&snapshot_mutex);
        int done = !snapshot.active;
        pthread_mutex_unlock(&snapshot_mutex);

        if (done) break;
        usleep(10000);
    }

    running = 0;
    pthread_cond_broadcast(&receptionQueue.condEmpty);
    pthread_cond_broadcast(&sendQueue.condEmpty);

    return NULL;
}

/* ==================== MAIN ==================== */

int main(int argc, char** argv) {

    MPI_Init_thread(&argc,&argv,MPI_THREAD_MULTIPLE,NULL);
    MPI_Comm_rank(MPI_COMM_WORLD,&my_rank);

    initQueue(&receptionQueue);
    initQueue(&sendQueue);
    pthread_mutex_init(&snapshot_mutex,NULL);
    init_snapshot();

    pthread_t recv_t, send_t, central_t;

    pthread_create(&recv_t,NULL,receiver_thread,NULL);
    pthread_create(&send_t,NULL,sender_thread,NULL);
    pthread_create(&central_t,NULL,central_thread,NULL);

    pthread_join(central_t,NULL);
    pthread_join(recv_t,NULL);
    pthread_join(send_t,NULL);

    MPI_Finalize();
    return 0;
}
