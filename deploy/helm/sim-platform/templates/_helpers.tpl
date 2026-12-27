{{/* Name of each part: <release>-postgres, <release>-api, ... */}}
{{- define "sim.name" -}}{{ .Release.Name }}-{{ .part }}{{- end -}}

{{- define "sim.labels" -}}
app.kubernetes.io/name: {{ .part }}
app.kubernetes.io/instance: {{ .root.Release.Name }}
app.kubernetes.io/part-of: sim-platform
{{- end -}}

{{- define "sim.selector" -}}
app.kubernetes.io/name: {{ .part }}
app.kubernetes.io/instance: {{ .root.Release.Name }}
{{- end -}}

{{/* Database and Valkey addresses, for the API and the dispatcher. */}}
{{- define "sim.serviceEnv" -}}
- name: POSTGRES_PASSWORD
  valueFrom:
    secretKeyRef: {name: {{ .Release.Name }}-postgres, key: password}
- name: DATABASE_URL
  value: postgresql://sim:$(POSTGRES_PASSWORD)@{{ .Release.Name }}-postgres:5432/sim
- name: VALKEY_URL
  value: redis://{{ .Release.Name }}-valkey:6379/0
{{- end -}}

{{/* The replay folder (with S3 it only holds replays being written), and a larger /dev/shm for Ray's object store. */}}
{{- define "sim.rayVolumes" -}}
{{ include "sim.replayVolume" . }}
- name: shm
  emptyDir: {medium: Memory, sizeLimit: 512Mi}
{{- end -}}

{{- define "sim.replayVolume" -}}
- name: replays
  {{- if .Values.replays.store }}
  emptyDir: {sizeLimit: 1Gi}
  {{- else }}
  hostPath: {path: {{ .Values.replays.hostPath }}, type: Directory}
  {{- end }}
{{- end -}}

{{/* For the API and the page: a normal user, no extra rights, and a file system that cannot be changed. */}}
{{- define "sim.locked" -}}
allowPrivilegeEscalation: false
readOnlyRootFilesystem: true
runAsNonRoot: true
capabilities: {drop: [ALL]}
seccompProfile: {type: RuntimeDefault}
{{- end -}}

{{- define "sim.rayMounts" -}}
- {name: replays, mountPath: /data/replays}
- {name: shm, mountPath: /dev/shm}
{{- end -}}

{{- define "sim.rayEnv" -}}
- {name: RAY_USAGE_STATS_ENABLED, value: "0"}
{{- end -}}
