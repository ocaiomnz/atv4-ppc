/* File: etapa4.c
 * Implementação da Etapa 4: Snapshot de Chandy-Lamport com Relógios Vetoriais
 * 
 * Compilação: mpicc -pthread -o etapa4 etapa4.c
 * Execução:   mpiexec -n 3 ./etapa4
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
#define SNAPSHOT_TAG 99  // Tag especial para mensagens de snapshot

// Estrutura do relógio vetorial
typedef struct Clock {
    int p[NUM_PROCESSES];
} Clock;

// Estrutura da mensagem
typedef struct Message {
    Clock clock;
    int src;
    int dest;
    int tag;
    int is_snapshot;     // Flag para identificar mensagem de snapshot
    int snapshot_id;     // ID do snapshot
} Message;

// Estrutura da fila (produtor/consumidor)
typedef struct Queue {
    Message buffer[BUFFER_SIZE];
    int front;
    int rear;
    int count;
    pthread_mutex_t mutex;
    pthread_cond_t condFull;
    pthread_cond_t condEmpty;
} Queue;

// Estrutura para estado do canal
typedef struct ChannelState {
    int from_process;
    int to_process;
    Message *messages;
    int message_count;
    int capacity;
} ChannelState;

// Estrutura para snapshot
typedef struct Snapshot {
    int snapshot_id;
    Clock local_state;
    ChannelState incoming_channels[NUM_PROCESSES];
    ChannelState outgoing_channels[NUM_PROCESSES];
    bool recorded[NUM_PROCESSES];        // Controle de gravação por processo
    bool markers_received[NUM_PROCESSES]; // Marcadores recebidos
    bool active;                         // Snapshot ativo?
} Snapshot;

// Variáveis globais por processo MPI
Queue receptionQueue;
Queue sendQueue;
int running = 1;
int my_rank;

// Variáveis para snapshot
Snapshot current_snapshot;
pthread_mutex_t snapshot_mutex;
int next_snapshot_id = 1;
bool snapshot_in_progress = false;

// Protótipos de função
void initQueue(Queue *q);
void destroyQueue(Queue *q);
int enqueue(Queue *q, Message msg);
Message dequeue(Queue *q);
int isQueueFull(Queue *q);
int isQueueEmpty(Queue *q);
void Event(int pid, Clock *clock, const char* label);
void Send(int pid, Clock *clock, int dest, const char* label);
void Receive(int pid, Clock *clock, const char* label);
void* receiver_thread(void* arg);
void* sender_thread(void* arg);
void* central_thread(void* arg);
void* snapshot_thread(void* arg);

// Funções de snapshot
void initiate_snapshot(int pid, Clock *clock);
void send_marker(int pid, int dest, int snapshot_id);
void record_local_state(int pid, Clock *clock, int snapshot_id);
void record_channel_state(int pid, int from_process, Message msg, int snapshot_id);
void print_snapshot_results(int pid, int snapshot_id);

/*--------------------------------------------------------------------*/
// Inicializa uma fila
void initQueue(Queue *q) {
    q->front = 0;
    q->rear = 0;
    q->count = 0;
    pthread_mutex_init(&q->mutex, NULL);
    pthread_cond_init(&q->condFull, NULL);
    pthread_cond_init(&q->condEmpty, NULL);
}

/*--------------------------------------------------------------------*/
// Destrói uma fila
void destroyQueue(Queue *q) {
    pthread_mutex_destroy(&q->mutex);
    pthread_cond_destroy(&q->condFull);
    pthread_cond_destroy(&q->condEmpty);
}

/*--------------------------------------------------------------------*/
// Verifica se a fila está cheia
int isQueueFull(Queue *q) {
    return q->count == BUFFER_SIZE;
}

/*--------------------------------------------------------------------*/
// Verifica se a fila está vazia
int isQueueEmpty(Queue *q) {
    return q->count == 0;
}

/*--------------------------------------------------------------------*/
// Adiciona uma mensagem na fila (produtor)
int enqueue(Queue *q, Message msg) {
    if (isQueueFull(q)) {
        return 0;
    }
    
    q->buffer[q->rear] = msg;
    q->rear = (q->rear + 1) % BUFFER_SIZE;
    q->count++;
    
    return 1;
}

/*--------------------------------------------------------------------*/
// Remove uma mensagem da fila (consumidor)
Message dequeue(Queue *q) {
    Message msg = q->buffer[q->front];
    q->front = (q->front + 1) % BUFFER_SIZE;
    q->count--;
    
    return msg;
}

/*--------------------------------------------------------------------*/
// Thread receptora: recebe mensagens MPI e coloca na fila de recepção
void* receiver_thread(void* arg) {
    MPI_Status status;
    
    while (running) {
        Message msg;
        
        // Recebe qualquer mensagem (de qualquer fonte)
        MPI_Recv(msg.clock.p, NUM_PROCESSES, MPI_INT, 
                 MPI_ANY_SOURCE, MPI_ANY_TAG, MPI_COMM_WORLD, &status);
        
        msg.src = status.MPI_SOURCE;
        msg.dest = my_rank;
        msg.tag = status.MPI_TAG;
        msg.is_snapshot = (status.MPI_TAG == SNAPSHOT_TAG) ? 1 : 0;
        msg.snapshot_id = 0;
        
        pthread_mutex_lock(&receptionQueue.mutex);
        
        while (isQueueFull(&receptionQueue) && running) {
            pthread_cond_wait(&receptionQueue.condFull, &receptionQueue.mutex);
        }
        
        if (!running) {
            pthread_mutex_unlock(&receptionQueue.mutex);
            break;
        }
        
        enqueue(&receptionQueue, msg);
        
        if (!msg.is_snapshot) {
            printf("(Receptor P%d) Recebeu msg normal de P%d (tag=%d) - Fila: %d/%d\n",
                   my_rank, msg.src, msg.tag, receptionQueue.count, BUFFER_SIZE);
        } else {
            printf("(Receptor P%d) Recebeu MARKER de snapshot de P%d - Fila: %d/%d\n",
                   my_rank, msg.src, receptionQueue.count, BUFFER_SIZE);
        }
        
        pthread_mutex_unlock(&receptionQueue.mutex);
        pthread_cond_signal(&receptionQueue.condEmpty);
    }
    
    printf("(Receptor P%d) Finalizando...\n", my_rank);
    return NULL;
}

/*--------------------------------------------------------------------*/
// Thread emissora: pega mensagens da fila de envio e envia via MPI
void* sender_thread(void* arg) {
    while (running) {
        pthread_mutex_lock(&sendQueue.mutex);
        
        while (isQueueEmpty(&sendQueue) && running) {
            pthread_cond_wait(&sendQueue.condEmpty, &sendQueue.mutex);
        }
        
        if (!running) {
            pthread_mutex_unlock(&sendQueue.mutex);
            break;
        }
        
        Message msg = dequeue(&sendQueue);
        pthread_mutex_unlock(&sendQueue.mutex);
        
        int tag = msg.is_snapshot ? SNAPSHOT_TAG : msg.tag;
        
        MPI_Send(msg.clock.p, NUM_PROCESSES, MPI_INT, 
                 msg.dest, tag, MPI_COMM_WORLD);
        
        if (!msg.is_snapshot) {
            printf("(Emissor P%d) Enviou msg normal para P%d (tag=%d) - Fila: %d/%d\n",
                   my_rank, msg.dest, msg.tag, sendQueue.count, BUFFER_SIZE);
        } else {
            printf("(Emissor P%d) Enviou MARKER de snapshot para P%d - Fila: %d/%d\n",
                   my_rank, msg.dest, sendQueue.count, BUFFER_SIZE);
        }
        
        pthread_cond_signal(&sendQueue.condFull);
    }
    
    printf("(Emissor P%d) Finalizando...\n", my_rank);
    return NULL;
}

/*--------------------------------------------------------------------*/
// Função Event: evento local
void Event(int pid, Clock *clock, const char* label) {
    clock->p[pid]++;
    
    printf("Evento '%s' em P%d. Relógio: (%d, %d, %d)\n", 
           label, pid, clock->p[0], clock->p[1], clock->p[2]);
}

/*--------------------------------------------------------------------*/
// Função Send: coloca mensagem na fila de envio
void Send(int pid, Clock *clock, int dest, const char* label) {
    clock->p[pid]++;
    
    Message msg;
    memcpy(&msg.clock, clock, sizeof(Clock));
    msg.src = pid;
    msg.dest = dest;
    msg.tag = 0;
    msg.is_snapshot = 0;
    msg.snapshot_id = 0;
    
    pthread_mutex_lock(&sendQueue.mutex);
    
    while (isQueueFull(&sendQueue)) {
        printf("(P%d) Fila de envio CHEIA! Aguardando espaço...\n", pid);
        pthread_cond_wait(&sendQueue.condFull, &sendQueue.mutex);
    }
    
    enqueue(&sendQueue, msg);
    
    pthread_mutex_unlock(&sendQueue.mutex);
    pthread_cond_signal(&sendQueue.condEmpty);
    
    printf("Send '%s': P%d -> P%d. Relógio: (%d, %d, %d)\n", 
           label, pid, dest, clock->p[0], clock->p[1], clock->p[2]);
}

/*--------------------------------------------------------------------*/
// Função Receive: pega mensagem da fila de recepção
void Receive(int pid, Clock *clock, const char* label) {
    pthread_mutex_lock(&receptionQueue.mutex);
    
    while (isQueueEmpty(&receptionQueue)) {
        printf("(P%d) Fila de recepção VAZIA! Aguardando mensagens...\n", pid);
        pthread_cond_wait(&receptionQueue.condEmpty, &receptionQueue.mutex);
    }
    
    Message msg = dequeue(&receptionQueue);
    
    pthread_mutex_unlock(&receptionQueue.mutex);
    pthread_cond_signal(&receptionQueue.condFull);
    
    // Verifica se é mensagem de snapshot
    if (msg.is_snapshot) {
        printf("(P%d) ATENÇÃO: Recebeu MARKER no Receive normal! Processando snapshot...\n", pid);
        
        pthread_mutex_lock(&snapshot_mutex);
        if (current_snapshot.active && !current_snapshot.markers_received[msg.src]) {
            current_snapshot.markers_received[msg.src] = true;
            
            // Verifica se todos os marcadores foram recebidos
            bool all_received = true;
            for (int i = 0; i < NUM_PROCESSES; i++) {
                if (i != pid && !current_snapshot.markers_received[i]) {
                    all_received = false;
                    break;
                }
            }
            
            if (all_received) {
                printf("\n*** P%d COMPLETOU SNAPSHOT #%d ***\n", pid, current_snapshot.snapshot_id);
                print_snapshot_results(pid, current_snapshot.snapshot_id);
                current_snapshot.active = false;
                snapshot_in_progress = false;
            }
        }
        pthread_mutex_unlock(&snapshot_mutex);
        return;
    }
    
    // Processamento normal de mensagem
    clock->p[pid]++;
    
    for (int i = 0; i < NUM_PROCESSES; i++) {
        if (msg.clock.p[i] > clock->p[i]) {
            clock->p[i] = msg.clock.p[i];
        }
    }
    
    // Se snapshot está ativo, grava mensagem no estado do canal
    pthread_mutex_lock(&snapshot_mutex);
    if (current_snapshot.active && !current_snapshot.markers_received[msg.src]) {
        record_channel_state(pid, msg.src, msg, current_snapshot.snapshot_id);
    }
    pthread_mutex_unlock(&snapshot_mutex);
    
    printf("Receive '%s': P%d <- P%d. Relógio: (%d, %d, %d)\n", 
           label, pid, msg.src, clock->p[0], clock->p[1], clock->p[2]);
}

/*--------------------------------------------------------------------*/
// Thread de snapshot: inicia o algoritmo periodicamente
void* snapshot_thread(void* arg) {
    Clock *clock = (Clock*) arg;
    
    usleep(300000);  // Aguarda inicialização
    
    // P0 inicia o snapshot
    if (my_rank == 0) {
        usleep(500000);  // Aguarda um pouco para o fluxo normal iniciar
        
        pthread_mutex_lock(&snapshot_mutex);
        if (!snapshot_in_progress) {
            printf("\n*** P%d INICIANDO SNAPSHOT #%d ***\n", my_rank, next_snapshot_id);
            initiate_snapshot(my_rank, clock);
        }
        pthread_mutex_unlock(&snapshot_mutex);
    }
    
    return NULL;
}

/*--------------------------------------------------------------------*/
// Inicia o algoritmo de snapshot (Chandy-Lamport)
void initiate_snapshot(int pid, Clock *clock) {
    snapshot_in_progress = true;
    
    // Inicializa estrutura do snapshot
    current_snapshot.snapshot_id = next_snapshot_id++;
    current_snapshot.active = true;
    
    for (int i = 0; i < NUM_PROCESSES; i++) {
        current_snapshot.markers_received[i] = false;
        current_snapshot.recorded[i] = false;
        current_snapshot.incoming_channels[i].from_process = i;
        current_snapshot.incoming_channels[i].to_process = pid;
        current_snapshot.incoming_channels[i].messages = NULL;
        current_snapshot.incoming_channels[i].message_count = 0;
        current_snapshot.incoming_channels[i].capacity = 0;
        
        current_snapshot.outgoing_channels[i].from_process = pid;
        current_snapshot.outgoing_channels[i].to_process = i;
        current_snapshot.outgoing_channels[i].messages = NULL;
        current_snapshot.outgoing_channels[i].message_count = 0;
        current_snapshot.outgoing_channels[i].capacity = 0;
    }
    
    // Grava estado local
    record_local_state(pid, clock, current_snapshot.snapshot_id);
    current_snapshot.recorded[pid] = true;
    current_snapshot.markers_received[pid] = true;
    
    // Envia marcadores para todos os outros processos
    for (int dest = 0; dest < NUM_PROCESSES; dest++) {
        if (dest != pid) {
            send_marker(pid, dest, current_snapshot.snapshot_id);
        }
    }
}

/*--------------------------------------------------------------------*/
// Envia marcador de snapshot
void send_marker(int pid, int dest, int snapshot_id) {
    Message marker;
    memset(&marker.clock, 0, sizeof(Clock));
    marker.src = pid;
    marker.dest = dest;
    marker.tag = SNAPSHOT_TAG;
    marker.is_snapshot = 1;
    marker.snapshot_id = snapshot_id;
    
    pthread_mutex_lock(&sendQueue.mutex);
    
    while (isQueueFull(&sendQueue)) {
        pthread_cond_wait(&sendQueue.condFull, &sendQueue.mutex);
    }
    
    enqueue(&sendQueue, marker);
    
    pthread_mutex_unlock(&sendQueue.mutex);
    pthread_cond_signal(&sendQueue.condEmpty);
}

/*--------------------------------------------------------------------*/
// Grava o estado local do processo
void record_local_state(int pid, Clock *clock, int snapshot_id) {
    memcpy(&current_snapshot.local_state, clock, sizeof(Clock));
    printf("\n>>> P%d GRAVOU ESTADO LOCAL no snapshot #%d: (%d, %d, %d)\n", 
           pid, snapshot_id, clock->p[0], clock->p[1], clock->p[2]);
}

/*--------------------------------------------------------------------*/
// Grava mensagem no estado do canal
void record_channel_state(int pid, int from_process, Message msg, int snapshot_id) {
    // Aloca/realoca espaço para mensagens
    ChannelState *channel = &current_snapshot.incoming_channels[from_process];
    
    if (channel->message_count >= channel->capacity) {
        channel->capacity = (channel->capacity == 0) ? 5 : channel->capacity * 2;
        channel->messages = realloc(channel->messages, channel->capacity * sizeof(Message));
    }
    
    channel->messages[channel->message_count++] = msg;
    
    printf(">>> P%d GRAVOU msg de P%d no canal (snapshot #%d) - Clock: (%d,%d,%d)\n",
           pid, from_process, snapshot_id, 
           msg.clock.p[0], msg.clock.p[1], msg.clock.p[2]);
}

/*--------------------------------------------------------------------*/
// Imprime resultados do snapshot
void print_snapshot_results(int pid, int snapshot_id) {
    printf("\n========================================\n");
    printf("RESULTADOS DO SNAPSHOT #%d (P%d)\n", snapshot_id, pid);
    printf("========================================\n");
    
    printf("\n--- ESTADO LOCAL ---\n");
    printf("Relógio vetorial: (%d, %d, %d)\n", 
           current_snapshot.local_state.p[0],
           current_snapshot.local_state.p[1],
           current_snapshot.local_state.p[2]);
    
    printf("\n--- ESTADO DOS CANAIS DE ENTRADA ---\n");
    for (int i = 0; i < NUM_PROCESSES; i++) {
        if (i != pid) {
            ChannelState *ch = &current_snapshot.incoming_channels[i];
            printf("Canal P%d -> P%d: %d mensagens\n", i, pid, ch->message_count);
            for (int j = 0; j < ch->message_count; j++) {
                printf("  [%d] Clock: (%d,%d,%d)\n", j+1,
                       ch->messages[j].clock.p[0],
                       ch->messages[j].clock.p[1],
                       ch->messages[j].clock.p[2]);
            }
        }
    }
    
    printf("\n========================================\n\n");
}

/*--------------------------------------------------------------------*/
// Thread central: executa o fluxo de eventos
void* central_thread(void* arg) {
    Clock clock = {{0, 0, 0}};
    
    printf("=== P%d iniciado ===\n", my_rank);
    printf("Relógio inicial: (%d, %d, %d)\n\n", 
           clock.p[0], clock.p[1], clock.p[2]);
    
    // Cria thread de snapshot
    pthread_t snap_thread;
    if (pthread_create(&snap_thread, NULL, snapshot_thread, (void*)&clock) != 0) {
        perror("Erro ao criar thread de snapshot");
    }
    
    usleep(100000 * (my_rank + 1));
    
    // Fluxo de eventos conforme diagrama
    if (my_rank == 0) {
        Event(0, &clock, "a");
        Send(0, &clock, 1, "b");
        Receive(0, &clock, "c (recebe de P1-h)");
        Send(0, &clock, 2, "d");
        Receive(0, &clock, "e (recebe de P2-l)");
        Send(0, &clock, 1, "f");
        Event(0, &clock, "g");
        
    } else if (my_rank == 1) {
        Send(1, &clock, 0, "h");
        Receive(1, &clock, "i (recebe de P0-b)");
        Receive(1, &clock, "j (recebe de P0-f)");
        
    } else if (my_rank == 2) {
        Event(2, &clock, "k");
        Send(2, &clock, 0, "l");
        Receive(2, &clock, "m (recebe de P0-d)");
    }
    
    printf("\n=== P%d finalizou fluxo principal ===\n", my_rank);
    printf("Relógio final: (%d, %d, %d)\n\n", 
           clock.p[0], clock.p[1], clock.p[2]);
    
    // Aguarda thread de snapshot terminar
    pthread_join(snap_thread, NULL);
    
    usleep(500000);
    running = 0;
    
    pthread_cond_broadcast(&receptionQueue.condEmpty);
    pthread_cond_broadcast(&receptionQueue.condFull);
    pthread_cond_broadcast(&sendQueue.condEmpty);
    pthread_cond_broadcast(&sendQueue.condFull);
    
    return NULL;
}

/*--------------------------------------------------------------------*/
int main(int argc, char** argv) {
    int provided;
    
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
    if (provided < MPI_THREAD_MULTIPLE) {
        printf("AVISO: MPI_THREAD_MULTIPLE não suportado completamente (%d)\n", provided);
    }
    
    MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
    
    initQueue(&receptionQueue);
    initQueue(&sendQueue);
    pthread_mutex_init(&snapshot_mutex, NULL);
    
    printf("\n========================================\n");
    printf("Processo P%d iniciando (SNAPSHOT ENABLED)\n", my_rank);
    printf("========================================\n\n");
    
    pthread_t receiver, sender, central;
    
    pthread_create(&receiver, NULL, receiver_thread, NULL);
    pthread_create(&sender, NULL, sender_thread, NULL);
    pthread_create(&central, NULL, central_thread, NULL);
    
    pthread_join(central, NULL);
    pthread_join(receiver, NULL);
    pthread_join(sender, NULL);
    
    // Libera memória alocada para canais
    if (current_snapshot.active || !current_snapshot.active) {
        for (int i = 0; i < NUM_PROCESSES; i++) {
            if (current_snapshot.incoming_channels[i].messages != NULL) {
                free(current_snapshot.incoming_channels[i].messages);
            }
            if (current_snapshot.outgoing_channels[i].messages != NULL) {
                free(current_snapshot.outgoing_channels[i].messages);
            }
        }
    }
    
    printf("\n=== ESTATÍSTICAS FINAIS P%d ===\n", my_rank);
    printf("Elementos restantes na fila de recepção: %d\n", receptionQueue.count);
    printf("Elementos restantes na fila de envio: %d\n", sendQueue.count);
    
    destroyQueue(&receptionQueue);
    destroyQueue(&sendQueue);
    pthread_mutex_destroy(&snapshot_mutex);
    
    MPI_Finalize();
    return 0;
}
