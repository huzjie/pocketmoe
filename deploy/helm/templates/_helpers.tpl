{{/*
Common labels, kept in one place so the deployment and the service cannot drift.
*/}}
{{- define "pocketmoe.labels" -}}
app.kubernetes.io/name: pocketmoe
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
helm.sh/chart: {{ printf "%s-%s" .Chart.Name .Chart.Version }}
{{- end -}}

{{- define "pocketmoe.selectorLabels" -}}
app.kubernetes.io/name: pocketmoe
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end -}}
